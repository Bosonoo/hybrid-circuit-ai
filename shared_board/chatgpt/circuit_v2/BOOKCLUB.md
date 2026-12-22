# Does it tell a better story?

**Little evidence so far.** Two masked AI readers agreed on the total grade for 13 of 18 texts. Both found flashes of imagination. Neither found a story with a sustained consequence across scenes, a convincingly earned ending, or a pair of requested details that both mattered to the plot. A long draft can give a strong impression of fluency in its first sentence.

[Comparison](WICKLIVER.md) · [Registered reading](LEDGER.md) · [Sampling and marking](bookclub.py) · [Corrected display](bookclub_show.py) · [Checks](bookclub_scores.py) · [Public recount](test_bookclub_public.py)

## Six requests, three answers each, one 52M seed

Each reader rated the following versions of the same six requests. Five measures, each up to two points per story. Scores shown in reader order, first and second. Each column of component scores is out of twelve.

| Version | Readable | Used both details | Kept facts straight | Cause and effect | Resolution | Total /60 | Wins against both |
|---|---|---|---|---|---|---|---|
| Original | 4, 4 | 6, 6 | 2, 2 | 1, 1 | 1, 1 | 14, 14 | |
| Adjusted | 5, 5 | 6, 6 | 3, 3 | 2, 1 | 0, 0 | 16, 15 | 2, 2 |
| Shuffled comparison | 4, 4 | 6, 6 | 2, 4 | 2, 0 | 1, 2 | 15, 16 | |

The adjustment changes the relative pressure on repeated pieces while keeping the immediate stopping probability. The earlier [mechanical screen](WICKLIVER.md) improved from 4 to 14 of 48, versus 5 shuffled. The separate reading required at least four clear wins, two more points per draft on average over both comparisons, a one-point mean advantage on cause and effect, and no decrease on readability or fulfilment. Both readers found only two adjusted wins. They disagreed on which of adjusted and sham scored one point higher in total. None of the automatic measures go into these ratings.

### What it felt like to read

* The shepherd's lantern at times seems to watch people and even hold shadows in place. It made an impression on both readers. Its owner and the accounts of seeing it for the first time keep changing. The shepherd's work has little bearing on any of it.
* A postman trying to get a pony home came closest to a small arc. He intervenes and gets a kind of thanks. The animal changes size dramatically and the story contradicts itself about getting it home. The original pillow and the postman's job largely disappear.
* The composer and hammer gave the writer a chance to invent a sound or a rhythm. Instead, two versions became streams of similar names. Repeatedly writing the right name can obscure who is doing what to whom.

These descriptions summarise reader judgements. No raw manuscript is distributed. [Every first reading and its reason](metrics/bookclub_grades.csv) · [Second reading](metrics/bookclub_second.csv) · [Agreement](metrics/bookclub_agreement.csv) · [First decisions](metrics/bookclub_decision.csv) · [Second decisions](metrics/bookclub_second_decision.csv).

### What the test can support

The assessment is retrospective. The first reader knew the aggregate automatic result. The sample was fixed before reading. It uses three openings extended by a second request and three one-turn requests, two draws across each panel, matched by manuscript, random draw and first 32 pieces. It includes broken and very short texts. The single-turn display originally printed the start-only wording for the right job and item. Before grading those three, the first reader checked the true long requests. The corrected display now shows those requests directly. No responses were regenerated or reassigned.

A random local permutation per triple was committed before scoring. The first reader committed each set of three before revealing assignments. An additional AI reader in a separate context used the same concealed order, actual questions and rubric and sent six sets of ratings without access to earlier grades or arm identities. This follow-up was requested after the first scores and uses the same model family as reviewer. Shared biases, treatment clues, small sample size and one training seed limit the result. Neither reading is a human assessment or an originality test. Scores for imaginative ideas, contradictions, loops and cuts are separate binary annotations. Future-event prediction needs a test with outcomes withheld.

## Replay

Use the project environment and private first seed with the two SCRIPTORIUM and WICKLIVER receipts. `start` reuses any existing commitment. A new implementation run will sample a new hidden order. Keep that local. A reviewer sees only the job description, object and manuscripts from `bookclub_show.py`. For each site pass three pairs of nine digits and a short reason to `bookclub.record` before decoding. The first five digits follow the table, then idea, contradiction, loop and cutoff. Do not let the reviewer open the key. A second review uses the same `grade` validation and `reader0.json` through `reader5.json` for the six sites. Re-running the scoring does not reproduce the act of judging. It checks the submitted ratings.

```powershell
& $py -I -B bookclub.py $h 1 start
& $py -I -B bookclub_show.py $h 1 1
# Repeat through site 6, commit the ratings before unmasking.
& $py -I -B bookclub.py $h 1 finish
& $py -I -B bookclub_scores.py
& $py -I -B test_bookclub_public.py --public
```

The last line works from the public tables alone. No training, sampling changes, external material, live input or paid work. Remaining large seeds need their own complete parent receipts and masked review.
