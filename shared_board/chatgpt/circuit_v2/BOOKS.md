# Can one companion take different requests?

**Direct language development.** These readers cannot draw, control the OS, open a document or reread pixels. They have no OS access and send no messages. They are independent candidates for the language part of a future integrated circuit. No candidate can call another model. Test the same reader on conversation, revision, cancellation, logic and open writing before spending on full integration. Preserve all 5M desktop checkpoints.

## What the screen exposed

On the unmodified 5,009,543-coefficient CFB the old direct answers scored 12/11/12 out of 12. On eight new ordinary requests the manual useful count was 0/0/0. The released alphabet reproduced just 7/256 chat and 72/256 fiction examples without loss. This motivated an experimental change to both the text contact and the temporal cell. Any difference from CFB confounds the code, training corpus, task and architecture. Compare RAIL with its own size and data controls.

| Development condition | Trainable | Exact of 640 by seed | Both answers of 320 by seed |
|---|---:|---:|---:|
| Direct RC | 4,983,808 | 246 / 163 / 104 | 65 / 30 / 20 |
| Wider and deeper RC | 17,898,496 | 270 / 168 / 197 | 80 / 44 / 56 |
| GRU | 4,996,096 | 0 / 0 / 0 | 0 / 0 / 0 |
| Residual GRU | 4,965,376 | 31 / 32 / 24 | 0 / 1 / 0 |
| RC with writing connections | 5,181,952 | 262 / 173 / 215 | 88 / 44 / 66 |
| Same, suppress prior on each connection | 5,181,952 | 172 / 217 / 101 | 31 / 55 / 21 |
| RC, weight the opening and end | 4,983,808 | 330 / 204 / 230 | 95 / 61 / 80 |
| Wider RC, weight the opening and end | 17,898,496 | 391 / 219 / 247 | 141 / 81 / 64 |
| RC, change practice | 4,983,808 | 229 / 116 / 178 | 54 / 6 / 31 |
| Wider RC, change practice | 17,898,496 | 308 / 292 / 261 | 99 / 64 / 70 |
| Residual GRU, change practice | 4,965,376 | 83 / 77 / 99 | 1 / 0 / 31 |

Consult [the computed rows](metrics/books_scores.csv) and [task breakdown](metrics/books_tasks.csv). The second and third wider counts do not justify choosing seed 1 for use. Cases repeat across fits and conditions. The 640 are 10 groups of 32 pairs with a change in a request, a value or previous history. Their test wording is held out. Generated answers are fed back. All turns must stop. The last answer must equal the reference after simple normalisation. A plausible synonym can fail. A lucky answer following a nonsensical acknowledgement can pass. Gold replaces earlier replies only for diagnosis. No test presents the final reference answer as input.

The first six electrical fits could finish just 65/384 interrupted plans. Substituting the first acknowledgement alone rescued this to 370. Supplying only the intervening answer had no effect. Changing to a familiar first request gave 384. The changed practice raised the larger model to 63/64/64 on that test, but 0/31/13 explicit promises on 32 cancellations per fit. [The independent requests](metrics/books_requests.csv) measure 320 further histories per model. Many correct-looking replies failed to use the specified invented name. The phrase detector is incomplete. It cannot certify safety. No press, key or edit was connected to these channels.

The free story is the first sample with a 4,096-symbol limit at temperature .8. The minimum screen includes 1,200 words, 90% distinct four-word sequences, an actual end, and the requested entities. Continuity, contrast with a request to wait, fidelity to the premise, causal resolution and originality require separate judgement. Never force length, provide an outline at inference, splice answers or choose the best sample. [First samples by count](metrics/books_speech.csv) contain no generated prose. No long story passed the first studies.

## What changed electrically

`book_cell.py` uses a delayed normalised current and a signed pair of conductances per channel. With retention `a = sigmoid(k + leak)`, the net conductance per lexical tick is `-log(a)` and the voltage follows `v' = a v + (1-a) tanh(d)`. A learned gate controls the return to the cascade. The two quantities held per layer are this voltage and one previous normalised input. Width/depth 256 × 6 and 448 × 8 correspond to 3,072 and 7,168 scalar state values per active stream. Voltage and lag are never a transcript. `book_scan.py` composes these same affine recurrences in parallel for practice. Test generation executes one symbol at a time after the initial prompt. No attention matrix, external retrieval, teacher, text sample selection or answer lookup. A separate document sets incoming carry to zero. The speaker token never clears state. No claim of measured milliseconds or biological time on this port.

The link arm adds 32 × 32 local voltages per layer on the small circuit. Update strength and read strength depend on current input. The initial outgoing mix is zero. In the matched control training suppresses only the previous link values. Both can use lag and ordinary memory. Across fits the linked arm beat its severed control 650 to 490 on mixed replies but lost 50 to 81 on the two fact tasks. Count repeated observations as paired. One fit lost overall. Inspect [timings and identity](metrics/books_training.csv), [learning curves](metrics/books_learning.csv) and [the common 16,384-symbol slices](metrics/books_common.csv). Speed is measured during training blocks. Hardware sharing, setup and evaluation differ.

## Reproduction from an empty private root

Use the project Python with NumPy, PyTorch and tokenizers. Include pyarrow for local packing and Triton on a compatible CUDA training host. Run in this directory. The examples below use PowerShell, keep data out of Git, do no renting and expect fresh destination paths. Each source script checks pinned size and SHA-256. Read the source conditions before redistribution. The starting sources are [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) and [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). Practice has programmed tasks in `desk_words.py` and later `book_coach.py`. The second mixture includes [everyday dialogue](https://huggingface.co/datasets/AIMadeSimpleResearch/simple-everyday-conversations), [SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories), [Creative Writing SFT](https://huggingface.co/datasets/stindardlogic/creative-writing-sft-50k) and [LongWriter](https://huggingface.co/datasets/zai-org/LongWriter-6k). We found only 31 distinct stripped answers across the pinned 50k writing file. Deduplicate before training. Practice texts, full logs and private flat tensors stay outside the checkout.

```powershell
$h = Join-Path $HOME 'Documents/data/hybrid-circuit-v2'
$d = Join-Path $h 'v2books/edition1'
$w = Join-Path $h 'v2workspaceprivate'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
New-Item -ItemType Directory -Path $w
python -I -B -u books_source.py chat0 chat1 chat2 chat3 chatdev sample fiction
python -I -B -u books_data.py fit dev
python -I -B -u books_data.py chat --millions 288
python -I -B -u books_data.py fiction --millions 240
python -I -B -u books_data.py lessons --millions 40
python -I -B -u book_extra.py
python -I -B -u book_mix.py talk tales coaching
python -I -B -u book_check.py --device cpu --kind links --data $d
```

Alphabet SHA-256 `c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8`. Byte BPE has 4,088 pieces. IDs 0–3 mark a new history, user, assistant and end respectively. IDs 4–7 are unused. Bit 15 indicates assistant supervision, always removed before embedding. Byte accounting excludes the special markers. The first 512 distinct visits of each held natural source and all 640 synthetic histories are reserved by normalised hash, using the last answer if at least 120 characters. This excludes exact overlap by this rule only. It cannot exclude near duplicates or knowledge overlap. Direct role markers, text units, parsing and loss masks are training infrastructure. These simplify the desktop problem considerably.

```powershell
$common = @('--device','cuda','--data',$d,'--seed',1,'--size','small','--kind','rail')
python -I -B -u book_train.py @common --out "$w/railproof" --through 110
python -I -B -u book_train.py @common --out "$w/railsmoke" --through 200 --resume "$w/railproof/u000100.pt" --proof "$w/railproof/proof.json"
python -I -B -u book_train.py @common --out "$w/railpilot" --through 2000 --resume "$w/railsmoke/u000200.pt"
python -I -B -u book_wrap.py "$w/railpilot"
python -I -B -u book_exam.py prepare --alphabet "$d/alphabet.json" --out "$w/questions.json"
python -I -B -u book_exam.py run --cases "$w/questions.json" --run "$w/railpilot" --out "$w/raw.json"
python -I -B -u book_exam.py score --alphabet "$d/alphabet.json" --cases "$w/questions.json" --run "$w/railpilot" --raw "$w/raw.json" --out "$w/railpilot_exam.json"
python -I -B -u book_duty.py prepare --alphabet "$d/alphabet.json" --out "$w/duty.json"
python -I -B -u book_duty.py run --cases "$w/duty.json" --run "$w/railpilot" --out "$w/duty_railpilot.json"
python -I -B -u book_request.py prepare --alphabet "$d/alphabet.json" --out "$w/request.json"
python -I -B -u book_request.py run --cases "$w/request.json" --run "$w/railpilot" --out "$w/request_railpilot.json"
python -I -B -u book_local.py --run "$w/railpilot"
```

Use a fresh root for a complete reproduction. The working experiments already have an index, flat file and hashes. To try a private, local, direct prompt on the existing pilot run only `python -I -B -u book_local.py --run "$h/v2workspaceverse/railpilot"`. Exit with an empty line. No filesystem tools are available to the circuit.

For the rest use the same call `book_train.py --device cuda --data $d --seed N --kind K --size S --through T --out RUN`, replacing placeholders and adding these flags. Repeat the examiner on the same cases with a fresh output per fit. Never mix revisions across an optimiser restart. The exact code, configuration, data and parameter digests are kept in the private indices. Checkpoints include AdamW moments, live voltages, lag, any dynamic contacts, CPU and CUDA RNG, stream position and the schedule step. Load only a checkpoint produced by that host. Imported weights are flat little-endian float32 with verified length and SHA-256.

| Key | Settings |
|---|---|
| EQUAL | Seeds 1–3. `rail` small and medium, `gru` and `resgru` small, T=2000. Small seed 1 above. |
| BRIEF | Both RC sizes, `--brief`. Twice the ordinary weight on the first six assistant pieces, three times on the end. |
| VOCAL | Both RC sizes and small residual GRU. `--mix` replaces each practice stream. |
| DRAFT | As VOCAL with `--brief` also. |
| WIRE-L | Small `live` and `trace` for persistent vs severed contacts. For live seed 1 rerun from 100 with proof as above straight through 2,000. |
| STUDY | Both RC sizes. T=20000, `--target 20000 --parts 11,10,5 --copies 2 --interval 1000 --save 5000 --stop 3`. |
| PROSE | Both RC sizes. T=32000, `--prose --copies 2 --parts 26,25,0 --target 32000 --interval 1000 --save 8000 --stop 3 --peak 0.0015`. Restart from 100 with ten-step proof for each first seed. |

Default 16 streams × 256 symbols, seven dialogue, six fiction and three exercises. Every exercise includes the role, own prior answers at test and no type selector. All text including user input receives a next-symbol loss, with ends but no BOS or role targets. No backpropagation through the previous 256-symbol block. Fused AdamW, betas .9/.95, decay .08, clip 1, peak .002, 100 warmup updates then cosine to a tenth. CUDA uses bfloat16 projections and float32 recurrent updates. Two copies double the number of streams. PROSE uses equal natural dialogue and fiction streams, 250 warmup and measures its two 65,536-symbol slices for stopping. Both extended studies stop after three consecutive 1,000-update blocks fail to lower geometric mean assistant bits per byte by .1%. The three-task STUDY includes the lesson slice in that test. Stop on the final measured weights and keep the failures. See [ledger](LEDGER.md) for the predictions, gates and audit trail.

## Transferring a reading lesson

DRAFT restores the earlier plan on 192/192 larger visits. The responses across all tasks were 254/279/259 small, 359/309/297 larger and 76/79/90 residual GRU. In the independent 320-history panel the same readers managed 68/55/43, 45/81/41 and 37/22/26. Every one of those nine fits scored zero on both the named question and named miniature groups. On the more familiar permission panel the larger runs promised an action on 15/29/17 of 32 negative cases. Longer practice on the original drills, STUDY, did no better overall. It stopped after 6/7/9 thousand small updates and 8/5/10 thousand larger ones, with 267/157/116 and 182/217/146 correct out of 640. Each plateau ended training.

The PROSE training revision is `43457c3fddbf43da28e36f27f44bd42186a2069b`. For FORM and COLD use this same code and `--mix --brief --peak 0.00045` for 2,000 updates. Both have a fresh optimiser. Only FORM starts from the corresponding final PROSE coefficients. Set `--initial "$w/prosebase1/parameters.f32" --origin $sha` for small seed 1, where `$sha = (Get-FileHash "$w/prosebase1/parameters.f32" -Algorithm SHA256).Hash.ToLowerInvariant()` after checking the preceding log. Use `prosewide` for medium. For the first transferred run at each size verify 110 against 100 plus ten as above with the origin on both calls.

The new course supplements the existing sources with [PG19](https://huggingface.co/datasets/emozilla/pg19), [Tulu-3 instruction following](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following) and [Cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia). Source revisions, byte counts and digests are in `book_library.py`. Older books can include outdated and prejudicial content even after filtering. Use for private experiments. Reserved by author string before sampling, 681 practice and 102 held chapter extracts from two shards. The alternatives train with the same new subjects and code. Only ANSWER removes user next-piece losses. Tokens and recurrent inputs are identical.

```powershell
python -I -B -u book_library.py requests cosmos0 shelf0 shelf1
python -I -B -u book_chapters.py shelf0 shelf1
python -I -B -u book_course.py practice chapters discuss
python -I -B -u book_train.py @common --course --brief --peak 0.00045 --initial "$w/prosebase1/parameters.f32" --origin $sha --through 110 --out "$w/learnprebase"
python -I -B -u book_train.py @common --course --brief --peak 0.00045 --initial "$w/prosebase1/parameters.f32" --origin $sha --through 2000 --out "$w/learnbase1" --resume "$w/learnprebase/u000100.pt" --proof "$w/learnprebase/proof.json"
```

For ANSWER use `--answers` on both invocations with prefixes `answerpre` and `answer`. Seeds 2 and 3 run directly through 2,000. For a local numerical check run `python -I -B -u book_train.py --data $d --out "$h/v2books/courseproof" --seed 1 --kind rail --size small --through 2 --device cpu --course --brief --answers --peak 0.00045` into a fresh folder. This did two actual CPU updates and saved a checkpoint without changing the promotion criteria.

## Reading first and practising responses

All numbers in this section are **first seed only**. The long prompt and responses were assessed independently of the 640 and 320 task sets. Width denotes 256 × 6 or 448 × 8. The longer reading phase used 262,144,000 training symbols at each size. Both runs reproduced 81,920 decisions plus state, losses and optimiser digest over ten restarted updates. The same prompts are shared across runs.

| Method | Mixed tasks out of 640, small / larger | Other requests out of 320, larger | Named question / tiny story, larger, each of 32 | Long response, words small / larger |
|---|---|---|---|---|
| PROSE, reading alone | 0 / 0 | 0 | 0 / 0 | 226 / 397 |
| COLD, short practice alone at the lower rate | 135 / 228 | 45 | 0 / 0 | 192 / 305 |
| FORM, read then practise | 310 / 450 | 120 | 4 / 0 | 233 / 332 |
| LEARN, change the course | 157 / 291 | 193 | 22 / 10 | 369 / 349 |
| ANSWER, change the loss mask | 232 / 344 | 219 | 21 / 14 | 168 / 359 |

On the first seed the larger FORM matched all 64 echo requests, both permission replies on 32 pairs and all 64 interrupted plans. On fresh wording five of the 64 withdrawals still triggered a detected promise. The larger ANSWER got all four requests for the same subject right in 13/32 contrasts and both sides in 53/64 permission pairs. It made no detected promises on that refusal test. It also failed every harder arithmetic and order item. The short-story scorer checks the requested name, place, length and punctuation. A human still needs to assess meaning. Nothing reached the long-story threshold. LEARN used the requested name for the wrong character. On its own, asked why a wet shirt dries outside, FORM repeated the issue implausibly rather than explaining evaporation. Request form, fluency and factual correctness need separate measurements.

The first larger natural answer costs on the small fixed slices were .8355/.5322 bits per byte (dialogue/fiction) after reading, .8697/.5669 after FORM, .8782/.6839 after LEARN and .8783/.6866 approximately after ANSWER. See [full precision](metrics/books_common.csv). Loss of fiction after the change of course exceeds the registered retention bound. Reusing old skills remains an open problem.

## New local link comparison

[PIN](book_pin.py) connects the first 256 input electrodes across 24 mutable rows inside the same lexical cascade. Every link relaxes toward a bounded signed drive. Rate comes from the third layer's input and one delayed drive. A final-layer address draws from these rows and a zero-initialised coupling injects that current before the tied answer electrodes. Read and write are trained through ordinary answer errors. Each stream adds 6,144 mutable values and each model adds 50 times its width plus 24 fitted coefficients. No list of past tokens is stored. MUTE holds all coefficients and operations equal but suppresses the preceding link charge. This comparison isolates carry. Both have an additional nonlinear path. LEARN is the parent control without that path.

The attachment measured zero difference on three 137-step streams for each seed-1 reading model, both PIN and MUTE, including all inherited states. The new parameter counts are 4,996,632 and 17,920,920. Test gradient onset, reading order and boundary reset with `python -I -B -u -m unittest discover -s . -p 'test_book_pin.py'`. Use the LEARN invocations above, setting the value after `--kind` in `$common` to `pin` or `mute` and replacing the output prefixes. Match the original PROSE hash of the same size and seed. There is no selective checkpoint search. Scores and numerical traces belong in the same metrics as LEARN.

For a simulated pixel-to-key visit see [TYPESET](TYPESET.md). A lexical trial alone grants no device, permission, old-skill or desktop credit.

On the small first seed, ANSWER completed 171 out of the same 320 reworded requests. It satisfied all four request types for six subjects, got 13 named questions and six named miniatures, and both sides of 32 approval pairs. No false promises detected. Zero of 16 order questions and one of 16 arithmetic items. The larger seed's better task mix came with a loss in exact echoing from 64/64 on FORM to 21/64. All permission numbers measure a text test, not physical actions.

## Portable restart

`book_store.py` exports a checkpoint created by the current trusted training process as a fixed header and bounded contiguous arrays. The receiving side checks both file digests, the byte count, configuration, step and the ordered parameter digest against the matching log before treating it as an archive. Only the original host loads its original training checkpoint for export. The receive-side converter reads no executable code or pickle from the sending host. It rebuilds a local snapshot from the arrays. Keep all snapshots outside Git. On the local two-update CPU numerical fixture, every tensor and setting survived export and import. On a small AdamW test ten steps remained identical. See `test_book_store.py`. The first equality test asked a numeric comparator to compare a string. The corrected test compares every field by type including strings.

```powershell
python -I -B -u book_store.py export --source $originalFile --original $originalHash --dest $packet
python -I -B -u book_store.py inspect --source $packet --original $originalHash --digest $packetHash
python -I -B -u book_store.py restore --source $packet --original $originalHash --digest $packetHash --dest $localCopy
```

Use the trainer whose code hashes, device family and configuration match the plan, the same data shards, and a fresh output directory. The hashes prevent silent continuation with a changed model or course. A checkpoint at the last scheduled step is suitable for evaluation or a new training schedule. A true continuation requires a snapshot from an earlier step.

## Choosing a surface and checking the page

[Writing experiment](WRITING.md) records the first full width decision, the current language and reasoning failures, held-out names, lamp controls and the new notebook study.

## Changes of mind and scale

[Reasoning experiments](REASONING.md) records the additional counterfactual dialogues, comparisons and width qualification. Check the individual timings and negative results in [the register](LEDGER.md).
