"""Teacher text for conversation (10 December 2026, overnight): short one-sentence answers, many more subjects.

Why: in the answering test (pass_marks_answer.txt) and the memory pilot (pass_marks_remember.txt) every network made
the answer cheaper after its own question but almost never said the subject, and wrote 1-2 long sentences of
babble. This text asks the same teacher (SmolLM2-360M-Instruct) for ONE short sentence, about about 340 more
subjects, so that saying the subject is the norm and copying it from the question cannot be replaced by memorising
each subject's answers.

The held-out tests stay exactly those of answer.py (the same split of the same questions); their answers are
written again by the teacher in the new style (greedy), and the old-style test set stays usable as it was.
No new question names a held-out new subject.

usage:
  python -I -B -u converse.py make [--limit 40]
  python -I -B -u converse.py selftest
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402
import answer_analysis as aa  # noqa: E402

WORK = an.DATA / "converse"
TEXT = WORK / "qa.txt"
TESTSET = WORK / "test.json"
OUT = HERE / "results" / "converse"
SYSTEM = "You are a friendly helper talking with a young child. Answer in one short, simple sentence."
SAMPLES = 5
SMALL_TALK_SAMPLES = 10
MAX_NEW = 40

MORE = {
    "animal": an._nouns(
        "puppy:puppies kitten pony:ponies lamb calf:calves chick mole badger skunk porcupine armadillo chipmunk ferret "
        "gerbil guinea_pig hare bison:bison buffalo:buffaloes yak antelope gazelle hyena jaguar panther lynx:lynxes "
        "walrus:walruses orca sea_lion puffin pelican stork heron woodpecker hummingbird sparrow pigeon seagull toucan "
        "vulture hawk falcon cricket grasshopper beetle moth caterpillar firefly:fireflies mosquito:mosquitoes wasp "
        "scorpion tadpole toad salamander newt iguana chameleon tortoise lobster shrimp:shrimp clam squid:squid eel "
        "goldfish:goldfish alligator platypus:platypuses meerkat lemur orangutan chimpanzee baboon mule rooster hen "
        "ox:oxen reindeer:reindeer wombat emu"),
    "plant food": an._nouns(
        "lime grapefruit blackberry cranberry fig nectarine pomegranate papaya tangerine cantaloupe "
        "broccoli:broccoli cauliflower:cauliflower spinach:spinach zucchini eggplant sweet_potato:sweet_potatoes turnip "
        "parsnip leek asparagus:asparagus artichoke kale:kale almond cashew hazelnut chestnut rhubarb:rhubarb "
        "ginger:ginger raisin"),
    "made food": [(w, w) for w in (
        "lemonade", "hot chocolate", "custard", "pudding", "gravy", "ketchup", "mustard", "mayonnaise",
        "peanut butter", "maple syrup", "cream", "tofu", "sausage", "bacon", "ham", "spaghetti", "macaroni",
        "porridge", "granola", "jelly", "candy", "fudge", "toffee", "caramel", "vinegar", "coffee", "cocoa",
        "milkshake", "smoothie", "sushi")],
    "thing": an._nouns(
        "scooter skateboard tractor helicopter submarine ship canoe sled wagon ambulance fire_truck motorcycle taxi "
        "van marker eraser ruler paintbrush:paintbrushes notebook envelope stamp globe magnet flashlight "
        "battery:batteries radio television keyboard watch:watches ring necklace bracelet button zipper shirt "
        "dress:dresses skirt sweater jacket scarf:scarves glove mitten boot sandal slipper raincoat cap apron belt "
        "bowl plate knife:knives pot pan kettle teapot jar bottle box:boxes bag wallet comb brush:brushes sponge vase "
        "rug sofa desk shelf:shelves drawer cupboard fence gate swing slide puzzle block marble whistle trumpet "
        "violin flute harp xylophone tambourine microphone trophy:trophies medal flag telescope microscope "
        "compass:compasses calendar alarm_clock piggy_bank wheelbarrow hose sprinkler watering_can sandcastle "
        "lunchbox:lunchboxes crib"),
    "place": [(w, w) for w in (
        "bank", "cinema", "theater", "stadium", "market", "pet shop", "bookshop", "ice rink", "harbor", "lighthouse",
        "campsite", "garage", "barn", "tree house", "hotel", "gym", "police station", "space station", "factory",
        "orchard", "pond", "meadow", "shopping mall", "car wash", "gas station", "carnival", "bowling alley",
        "art gallery", "music shop", "church")],
    "job": an._nouns(
        "plumber electrician cashier lifeguard photographer magician actor writer musician drummer coach soldier "
        "king queen prince princess:princesses knight cowboy captain detective explorer inventor engineer architect "
        "hairdresser tailor butcher florist janitor cook nanny:nannies shepherd beekeeper lumberjack ranger "
        "pharmacist surgeon reporter referee puppeteer"),
}
MORE_NATURE = [("hail", 0, "hail"), ("a tornado", 0, "tornado"), ("a hurricane", 0, "hurricane"),
               ("the tide", 0, "tide"), ("a glacier", 0, "glacier"), ("an iceberg", 0, "iceberg"),
               ("a canyon", 0, "canyon"), ("a puddle", 0, "puddle"), ("dew", 0, "dew"), ("frost", 0, "frost"),
               ("mud", 0, "mud"), ("hills", 1, "hill|hills"), ("the planets", 1, "planet|planets"),
               ("a comet", 0, "comet"), ("a shadow", 0, "shadow"), ("the air", 0, "air"), ("steam", 0, "steam"),
               ("a breeze", 0, "breeze"), ("an earthquake", 0, "earthquake")]
MORE_TALK = [
    "Hey there!", "Good evening!", "Hello, friend!", "What are you doing?", "Are you happy?", "Are you sleepy?",
    "Do you like cats?", "Do you like dogs?", "Can you dance?", "Can you jump?", "Do you like ice cream?",
    "What makes you laugh?", "What do you do for fun?", "Can you be my helper?", "I made a sandcastle!",
    "I can ride a bike now!", "I lost my tooth!", "My friend is sick.", "I miss my grandma.", "I am excited!",
    "I am angry.", "I am cold.", "I am hot.", "I am thirsty.", "I want to play outside.", "It is raining today.",
    "It is sunny today.", "I like dinosaurs.", "I have a cat.", "I have a little sister.", "My dog is funny.",
    "Can you say something nice?", "Tell me something funny.", "Tell me a fun fact.", "What day is it today?",
    "What is your favorite song?", "What is your favorite book?", "What is your favorite toy?",
    "What do you dream about?", "Do you like school?", "Do you like to draw?", "Can you help me tie my shoes?",
    "Can you help me find my sock?", "Why is the grass green?", "Why do birds sing?", "Why do cats purr?",
    "Why is the sea salty?", "What is the moon made of?", "How do fish breathe?", "Where does rain come from?",
    "How many days are in a week?", "What is three plus one?", "Can you count to ten?", "What color is a banana?",
    "Say hello to my teddy.", "Night night!", "Good job!", "Sorry!", "Yes!", "No!", "Please help me.",
    "I don't know.", "What should we play?", "Let's go to the park!", "Do you want to be friends?",
    "Bye bye!", "Have a nice day!", "You are funny!", "I like you.", "Thank you so much!"]


def questions():
    """answer.py's questions and split, plus the new subjects (all practice). Returns practice, new pairings, new
    subjects (both of the last as answer.py has them), and the small-talk lines to practise."""
    base = an.all_questions()
    practice, new_pair, new_subj = an.split_questions(base)
    held_words = sorted({w for q in new_subj for w in q["words"]})
    known = {(q["cat"], q["subject"]) for q in base}
    extra = []
    for cat, nouns in MORE.items():
        for s, p in nouns:
            if (cat, s) in known:
                continue
            words = sorted({s, p})
            for j, pat in enumerate(an.CATS[cat]["patterns"]):
                extra.append(dict(q=pat.format(a=an._a(s), s=s, p=p), cat=cat, subject=s, words=words, pattern=j))
    for t, pl, w in MORE_NATURE:
        for j, pat in enumerate(an.NATURE_PATTERNS):
            q = pat.format(t=t, does="do" if pl else "does", **{"is": "are" if pl else "is", "Is": "Are" if pl else "Is"})
            extra.append(dict(q=q, cat="nature", subject=t, words=w.split("|"), pattern=j))
    test_q = {q["q"] for q in new_pair + new_subj}
    extra = [q for q in extra if q["q"] not in test_q and not an.mentions(q["q"], held_words)]
    # (fixed 10 Dec, 5:55 pm: two MORE_TALK lines were new-pairing test questions; the text made before this fix is
    # purged of them by purge() below)
    talk_lines = [s for s in dict.fromkeys(an.SMALL_TALK + MORE_TALK) if s not in an.SMALL_TALK_NEW
                  and s not in test_q and not an.mentions(s, held_words)]
    return practice + extra, new_pair, new_subj, talk_lines, held_words


def purge():
    """Take out of the training part of qa.txt every record whose question is a test question or names a held-out
    subject (the text made before the fix above held 20 such records). The test records at the end stay as they are."""
    _, new_pair, new_subj, _, held_words = questions()
    test_q = {q["q"] for q in new_pair + new_subj} | set(an.SMALL_TALK_NEW)
    tests = json.loads(TESTSET.read_text(encoding="utf-8"))
    test_text = "".join(an.record(q["q"], q["answer"]) for q in tests)
    text = TEXT.read_text(encoding="utf-8")
    assert text.endswith(test_text), "the test records are not at the end of the file"
    body = text[:-len(test_text)]
    recs = [m.group(0) for m in aa.REC.finditer(body)]
    assert "".join(recs) == body, "the training part is not made only of records"
    keep = [r for r in recs if aa.REC.match(r).group(1) not in test_q and not an.mentions(aa.REC.match(r).group(1), held_words)]
    gone = sorted({aa.REC.match(r).group(1) for r in recs} - {aa.REC.match(r).group(1) for r in keep})
    TEXT.write_text("".join(keep) + test_text, encoding="utf-8", newline="\n")
    cj = OUT / "corpus.json"
    summary = json.loads(cj.read_text(encoding="utf-8"))
    summary["purged"] = dict(records=len(recs) - len(keep), questions=gone,
                             note="test questions found among the small-talk lines; taken out before any training")
    summary["answers"] = len(keep)
    summary["text_chars"] = len("".join(keep) + test_text)
    cj.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"purged {len(recs) - len(keep)} records: {gone}; {len(keep)} kept", flush=True)


def make(limit=0, batch=32):
    t0 = time.perf_counter()
    practice, new_pair, new_subj, talk_lines, _ = questions()
    old_tests = json.loads(an.TESTSET.read_text(encoding="utf-8"))
    if limit:
        practice, talk_lines, old_tests = practice[:limit], talk_lines[:limit // 4], old_tests[:limit // 2]
    print(f"{len(practice)} practice questions ({len(new_pair)} new pairings and {len(new_subj)} new subjects held out), "
          f"{len(talk_lines)} small-talk lines", flush=True)
    an.SYSTEM = SYSTEM                                         # Teacher.answer reads answer.SYSTEM
    teacher = an.Teacher()
    WORK.mkdir(parents=True, exist_ok=True)
    jobs = [(q["q"], SAMPLES) for q in practice] + [(s, SMALL_TALK_SAMPLES) for s in talk_lines]
    recs, dropped = [], 0
    for i in range(0, len(jobs), batch):
        part = jobs[i:i + batch]
        got = teacher.answer([q for q, _ in part], n=max(k for _, k in part), sample=True, seed=5000 + i,
                             max_new=MAX_NEW)
        for (q, k), answers in zip(part, got):
            for a in answers[:k]:
                a = an.clean(a)
                if a is None:
                    dropped += 1
                else:
                    recs.append(an.record(q, a))
        if (i // batch) % 20 == 0:
            print(f"  {i + len(part)}/{len(jobs)} questions, {len(recs)} answers kept, {dropped} dropped, "
                  f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    random.Random(3).shuffle(recs)
    tests = [dict(q) for q in old_tests]
    for i in range(0, len(tests), 2 * batch):
        part = tests[i:i + 2 * batch]
        for q, (a,) in zip(part, teacher.answer([q["q"] for q in part], n=1, sample=False, max_new=MAX_NEW)):
            q["answer_long_style"] = q["answer"]
            q["answer"] = an.clean(a)
    tests = [q for q in tests if q["answer"]]
    for q in tests:
        q["teacher_names_subject"] = bool(q["words"]) and an.mentions(q["answer"], q["words"])
    test_text = "".join(an.record(q["q"], q["answer"]) for q in tests)
    text = "".join(recs) + test_text
    share = len(test_text) / len(text)
    assert limit or share < 0.045, f"the test text is {share:.1%} of the file; it must sit inside the held-out last 5%"
    path, tpath = (TEXT, TESTSET) if not limit else (TEXT.with_name("qa_trial.txt"), TESTSET.with_name("test_trial.json"))
    path.write_text(text, encoding="utf-8", newline="\n")
    tpath.write_text(json.dumps(tests, indent=1), encoding="utf-8")
    lens = np.array([len(r) for r in recs])
    summary = dict(system_prompt=SYSTEM, samples=SAMPLES, small_talk_samples=SMALL_TALK_SAMPLES, max_new_tokens=MAX_NEW,
                   practice_questions=len(practice), small_talk_lines=len(talk_lines), answers=len(recs),
                   dropped=dropped, record_chars_median=float(np.median(lens)), record_chars_p95=float(np.percentile(lens, 95)),
                   records_over_129_pct=round(100.0 * float(np.mean(lens > 129)), 2), text_chars=len(text),
                   test_questions=len(tests), test_share=round(share, 4),
                   teacher_names_subject_pct={s: round(100.0 * float(np.mean([q["teacher_names_subject"] for q in tests
                                                                              if q["set"] == s])), 1)
                                              for s in ("new pairing", "new subject")},
                   minutes=round((time.perf_counter() - t0) / 60, 1), examples=recs[:15],
                   test_examples=[dict(q=q["q"], a=q["answer"], old=q["answer_long_style"]) for q in tests[::40]])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("corpus.json" if not limit else "corpus_trial.json")).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("examples", "test_examples")}), flush=True)
    for r in recs[:8]:
        print("  " + r.strip().replace("\n", " | "), flush=True)
    print("exit=0", flush=True)


def selftest():
    ok = True

    def check(label, cond, note=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"selftest {'ok  ' if cond else 'FAIL'} {label} {note}", flush=True)

    practice, new_pair, new_subj, talk_lines, held = questions()
    base_practice, bp, bs = an.split_questions(an.all_questions())
    check("the held-out tests are answer.py's own", [q["q"] for q in new_pair] == [q["q"] for q in bp]
          and [q["q"] for q in new_subj] == [q["q"] for q in bs])
    check("no practice question is a test question", not ({q["q"] for q in practice} & {q["q"] for q in new_pair + new_subj}))
    check("no practice question names a held-out new subject", not any(an.mentions(q["q"], held) for q in practice),
          f"({len(held)} words)")
    check("every question is different", len({q["q"] for q in practice}) == len(practice),
          f"({len(practice)} practice: {len(base_practice)} old, {len(practice) - len(base_practice)} new; "
          f"{len({(q['cat'], q['subject']) for q in practice})} subjects)")
    check("no new small talk is practised", not (set(talk_lines) & set(an.SMALL_TALK_NEW)), f"({len(talk_lines)} lines)")
    check("no small-talk line is a test question or names a held-out subject",
          not (set(talk_lines) & {q["q"] for q in new_pair + new_subj}) and not any(an.mentions(s, held) for s in talk_lines))
    if TEXT.exists() and TESTSET.exists():
        tr = [m.group(1) for m in aa.REC.finditer(TEXT.read_text(encoding="utf-8"))]
        tests = json.loads(TESTSET.read_text(encoding="utf-8"))
        n_test = len(tests)
        trained = set(tr[:len(tr) - n_test])
        check("the text made: no test question among its training records",
              not (trained & ({q["q"] for q in tests} | set(an.SMALL_TALK_NEW))),
              f"({sorted(trained & {q['q'] for q in tests})[:5]})")
    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "selftest":
        sys.exit(selftest())
    if cmd == "purge":
        sys.exit(purge())
    if cmd == "make":
        make(int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 0)
    else:
        print(__doc__)
