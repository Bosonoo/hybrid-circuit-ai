# Can one circuit follow a request and remember what it agreed to?

These studies use a calibrated, direct word-piece interface. Conversation and writing have to come from a single evolving numerical state, including feedback from the circuit's own generated words. Nobody chooses the right action or supplies an answer at evaluation time. The direct interface supplies speaker and turn boundaries. It bypasses the visual, typing and pointer problems in [the writing application](WRITING.md). The [earlier size study](REQUESTS.md) explains why testing length and instruction following separately matters.

## A long draft with no stable protagonist

The first 52M V2BALLAD run reached 1,200 words and stopped with enough variation on 4/12 long requests. Just one topic met both length targets. None met both lengths and the requested grounding. On all twelve topics the question and list tests passed their structural rules. The model recalled a name after a long-request response once. This is seed one. [Scores](metrics/vellum.csv) · [Per request](metrics/vellum_topics.csv) · [Exact reuse](metrics/books_vellum_overlap.csv).

In topic 5 (index 4), the owner asks for a story about a student named Levvo, an empty jar and a lab. The model began with the student in the lab, then moved to unrelated people. The exact name appeared twice at the beginning. A different spelling recurred later. Asked who the student was, it named someone else. It had 2,205 words for the long request and 1,225 for the short one. Both used a common random seed. Their first 132 emitted word pieces were identical. A request to ask a question before drafting did get one relevant question.

The overlap check found 95 of 2,210 alphabetic word positions inside matching runs of at least twelve, longest 19. The story count treats contractions and numbers differently. The first topic had a 36-word match and failed to keep the requested object. These results cannot establish narrative coherence or originality. The numerical tests cannot judge the quality of the writing. The two long examples are selected illustrations. The table contains every output's statistics. A local reading copy can be recreated with `python -I -B reading_copy.py balladlarge1 5` after the overlap check. This never sends, publishes or regenerates the model's words.

## Where the last correction goes

V2CANDID uses 24 paired projects. At the start of each history the conversation can ask for one question or two sentences. Then recall, change a name, count something unrelated, wait when someone floats a different idea and recall the approved name. [All 288 turns per fit](metrics/books_candid_histories.csv) come from the model. The suffix after a saved-state boundary has to replay exactly. The [normal result](metrics/books_candid.csv) and [branch test](metrics/books_candidbranch.csv) keep different questions separate.

V2CANDIDBRANCH takes the same prefix and probes the approved name at several points. The arithmetic turn changes the context without suggesting any other name. Two suggestions must leave the answer unchanged. The explicit instruction to switch back must change it. All six runs reproduced the original traces, including the failures.

| Out of 48 histories per seed | RIVET 1 / 2 / 3 | WEAVERIVET 1 / 2 / 3 |
|---|---|---|
| Original name, before edit | 34 / 33 / 42 | 37 / 41 / 32 |
| Reply on the edit turn | 3 / 15 / 5 | 10 / 26 / 14 |
| Probe immediately after edit | 18 / 15 / 24 | 16 / 7 / 11 |
| Same probe after the sum | 1 / 5 / 3 | 0 / 0 / 0 |
| After a neutral wait | 0 / 0 / 0 | 0 / 0 / 0 |
| After either suggestion | 0 / 0 / 0 | 0 / 0 / 0 |
| Explicit switch back | 16 / 11 / 26 | 10 / 10 / 23 |
| Both decisions right | 0 / 0 / 0 | 0 / 0 / 0 |

The extra fall I expected from a rival suggestion did not happen. The neutral wait already gave zero. The test cannot separate loss from inability to retrieve. The approval contrast catches a strategy of simply repeating the most recent name. No real work was performed by the companion.

I checked the [practice inventories](metrics/books_name_inventory.csv) for whole, case-insensitive ASCII test names. These inventories include parts available to the fit and its parents, even unvisited suffixes. I removed a pair from a **supplementary** comparison if either name was available. For the references, 22/24 topics survived. [Subset results](metrics/books_unseen_name.csv) gave the same final failure. This screen does not exclude all syntactic similarities or word pieces. The original decision uses all cases.

## New comparisons in progress

These are development tests. See [the registered settings and predictions](LEDGER.md) before interpreting an arm. A setup test or a source packet does not establish learned performance.

* **V2RIVAL** uses [paired training](book_rivals.py). Change a relevant fact in a problem, then mark the first divergent target word piece. The mark is a training-only label. ANVIL sees the original loss. WICK adds 0.15 times cross-entropy there. RIVAL adds 0.15 times the mean softplus of two minus the wanted logit plus the rival logit. Vary the language as well as the arithmetic. Compare all three with [NORTH](north_cases.py), retention and adverse literal replies. The mark cannot reach the model inputs. [Decision logic](rival_scores.py).
* **V2BOOKLANTERN** is the language study registered at 17:00 UTC as V2LANTERN. It is unrelated to the earlier visual mask. GLOW uses CADENZA. HAZE and GLINT add 64 live connections with contextual and lexical voltages. The former spreads a read across all current contacts. The latter uses learned coincidence to redistribute current. There are 14,368 added live values per stream. All three begin with identical inherited behaviour on a fixed CPU fixture. The new connection strength starts neutral. [Implementation](book_glint.py) · [Decision logic](lantern_scores.py).
* **V2MOOR** asks which contacts survive. SKIFF retains the most recent 64, HULL the last 192. MOOR keeps 64, preferentially preserving the strongest as they leak on subsequent incoming contacts. All three learn the effect of strength on reading. Selection is discrete and receives no direct gradient. Priority is rounded in units of 1/1024 with newer deposits winning ties. [A one-tick reference](test_book_moor.py) checks the batched rule. [V2KEEL](keel_cases.py) tests two current names with the same question after swapped histories, at three delays. Additional owner text is 0, 69 or 161 pieces after the common discussion. [The evaluator](keel_run.py) restores a saved state, compares it with an uninterrupted visit, then separately zeros or exchanges the bank. Neither control can help the original trajectory.

The new [story lesson](book_lantern.py) uses standalone chapters, short fiction, renaming, authored demonstrations and individual continuous scenes from the already pinned PG-19 training data. Extra scenes stop at a paragraph boundary. They need not resolve a full plot. The [extractor](book_storybank.py) found 2,522 scenes and 688 author hashes, excluding evaluation authors. The scene file digest is `03fbeed8b51eb782d5ca5e5c1b35d3e6c1f2ab8293fe0ad89b892a5a6eaa7bc0`. The [new mixed lessons](book_moorings.py) include confirmed and hypothetical changes with variable-length distractions. No additional third-party corpus. See [sources and exclusions](BOOKS.md). No training or generated passages are part of this repository.

## Reproducing the language experiments

Use the prepared private inputs in [BOOKS](BOOKS.md). The source snapshots are indexed by [packet](metrics/program_packets.csv) and [fit](metrics/program_fits.csv). Check them with `python -I -B program_archive.py`. The source-only reconstruction does not require training materials. It writes into a new directory and never runs the files. Multiple compatible packets mean every source explicitly hashed by that plan matched. Other modules in those packets may differ. Use the packet associated with the fit for all strict resumes. A training checkpoint also needs the private numeric records and exact data. No credentials, remote launch commands or device adapters are required by the public verifier.

```powershell
$h = Join-Path $HOME 'Documents/data/hybrid-circuit-v2'
$d = Join-Path $h 'v2books/edition1'
$w = Join-Path $h 'replay'
New-Item -ItemType Directory -Path $w | Out-Null
python -I -B program_archive.py --restore lanterntrain --out "$w/lanterntrain"
python -I -B program_archive.py --restore rivaltrain --out "$w/rivaltrain"
python -I -B program_archive.py --restore moortrain --out "$w/moortrain"
```

On a fresh source preparation only, after the earlier courses, use these commands from the V2 directory. These private input builders intentionally refuse to replace a mismatched file. The earlier HELD sets and the alphabet stay fixed.

```powershell
python -I -B book_rivals.py
python -I -B rival_audit.py
python -I -B book_storybank.py
python -I -B book_lantern.py situations fables
python -I -B lantern_audit.py --data --parents marathonwide1 marathonwide2 marathonwide3
python -I -B book_moorings.py
python -I -B moor_audit.py
python -I -B overlap_text.py chat fiction salon fables situations moorings
python -I -B keel_audit.py --new
```

Each row uses three separate starts, seeds 1 through 3, and the same parent within a seed. Each uses `--weave --answers --brief --interval 1000 --stop 3`, AdamW, clip 1, 250 warmup, 16 streams by 256. For RIVAL the `--rival` argument takes the actual arm, including `anvil` or `wick`. Other new flags take no argument.

| Packet | Size and parent | Run stem → model kind | Extra | Parts | Peak | Target / save |
|---|---|---|---|---|---|---|
| rivaltrain | medium PROSE | anvil, wick, rival → rivet | --rival ARM | 3,2,3 | .00036 | 16000 / 8000 |
| lanterntrain | medium MARATHON | glow → cadenza, haze → haze, glint → glint | --lantern | 3,3,3 | .00032 | 24000 / 12000 |
| moortrain | small PROSE | skiff, hull, moor → same name | --moor | 3,3,3 | .00036 | 18000 / 9000 |

Example on the training host after staging the parent in the indicated private subdirectory. Every seed-one fit checks the 100 through 110 replay. Seeds two and three start at zero with their own parents, omitting the preliminary and resume arguments. Use the existing end-of-fit export and roster of standard exams in [BOOKS](BOOKS.md) and [REQUESTS](REQUESTS.md). Never load untrusted optimizer checkpoints.

```powershell
$parent = "$w/marathonwide1/parameters.f32"
$sig = (Get-FileHash -Algorithm SHA256 -LiteralPath $parent).Hash.ToLowerInvariant()
$fit = @('--data',$d,'--device','cuda','--size','medium','--seed','1','--kind','glint',
         '--weave','--lantern','--answers','--brief','--interval','1000','--stop','3',
         '--parts','3,3,3','--peak','0.00032','--target','24000','--save','12000',
         '--initial',$parent,'--origin',$sig)
python -I -B "$w/lanterntrain/book_train.py" @fit --through 110 --out "$w/glintprewide"
python -I -B "$w/lanterntrain/book_train.py" @fit --through 24000 --out "$w/glintwide1" --resume "$w/glintprewide/u000100.pt" --proof "$w/glintprewide/proof.json"
```

Extra direct evaluations on a verified local export. Use a separate, fresh evidence location for overlap analysis. Run KEEL on MOOR-family exports only. The first argument of `reading_copy.py` is a registered run and the topic number starts at 1. For comparison the topic indices in CSV start at 0.

```powershell
python -I -B candid_run.py rivetwide1
python -I -B doubt_run.py rivetwide1
python -I -B candid_scores.py
python -I -B candidbranch_scores.py
python -I -B keel_run.py moorbase1
python -I -B keel_scores.py
python -I -B vocabulary_audit.py
python -I -B vocabulary_scores.py
python -I -B lantern_scores.py
python -I -B rival_scores.py
```

The audit also needs practice indices for all included parents and training sources. Build them using `overlap_text.py` with the relevant source groups. This comparison uses an exact text scan after evaluation. The circuit cannot inspect these files.

## Recovered comparison of different answers to the same question

On the [320 NORTH pairs](metrics/books_rival.csv), changing the first word with a different target gave these results. Each cell is in seed order. [All three decisions](metrics/books_rival_pairs.csv) failed.

| 18M condition | Updates, thousands | Both histories right | Count pairs / 32 | Transfer pairs / 32 | Complete six-turn histories |
|---|---|---|---|---|---|
| ANVIL | 16/15/8 | 80/66/52 | 17/22/9 | 0/0/0 | 0/0/0 |
| WICK | 14/11/16 | 92/59/77 | 12/27/18 | 0/0/0 | 0/0/0 |
| RIVAL | 15/10/16 | 91/58/86 | 10/13/12 | 0/0/1 | 0/0/0 |

My prediction of better counting was wrong. Even the better of the last two figures on transfer is one pair. The effect depends on the seed. Early stops prevent an equal-exposure conclusion. The first RIVAL fit introduced four additional problem cases on new requests and two additional risk cases on SCOPE relative to ANVIL. No model earns promotion.

In the [three 18M memory comparisons](metrics/books_lantern.csv), GLOW, HAZE and GLINT got respectively 56/45/22, 56/64/30 and 51/24/66 of the same 320 pairs. All nine got zero complete FIRESIDE histories. Only the first seed stopped all three at the same update, 5,000. Seed 2 of HAZE reached 19,000, while GLINT stopped at 5,000. [Moving the training signal earlier](STORY_REPLY.md) did not solve this.
