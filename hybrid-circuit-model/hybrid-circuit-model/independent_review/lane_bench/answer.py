"""Answering: a small language model's answers taught into the circuit, then tested and typed (10 December 2026).
Marks and predictions, written before this script: pass_marks_answer.txt.

  make      the teacher (SmolLM2-360M-Instruct, on the graphics card) answers the practice and test questions;
            writes the question-and-answer text and the test set beside the repository (DATA/answer)
  gru       lang/baselines.py's own training, run unchanged, with its network kept afterwards
  test      the answering tests (marks A3, A4; the GRU too) and examples
  speak     answers typed through the frequency line (mark A5): talk.py's closed loop and 64-key typist
  chat      ask it things yourself (prints its answers; --line types them through the frequency keyboard)
  selftest, digest

usage:
  python -I -B -u answer.py make [--limit 40]
  python -I -B -u answer.py gru --seed 1 --lr 0.002 --passes 10
  python -I -B -u answer.py test --seed 1 [--kind circuit|gru]
  python -I -B -u answer.py speak --seed 1
  python -I -B    answer.py chat --seed 1 [--line] [--temp 0.5]
  python -I -B -u answer.py selftest
  python -I -B    answer.py digest
"""
import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import talk  # noqa: E402  (puts the project on the path, as lane_bench does)
from lang.chars import Vocab, load_text, split_text  # noqa: E402
from lang.circuit_lm import CircuitLM  # noqa: E402

DATA = talk.DATA
TEACHER_DIR = DATA / "models" / "SmolLM2-360M-Instruct"
WORK = DATA / "answer"                       # the text, the test set and the networks: beside the repository
TEXT = WORK / "qa.txt"
TESTSET = WORK / "test.json"
OUT = HERE / "results" / "answer"
SYSTEM = "You are a friendly helper talking with a young child. Answer in one or two short, simple sentences."
SAMPLES = 10                                 # sampled answers per practice question
MAX_ANS = 240
ANSWER_TEMP = 0.5
ANSWER_CHARS = 200
SPEAK_BEATS = 1500                           # 30 s through the frequency line per question


# ------------------------------------------------------------------------------------ the questions
def _nouns(spec):
    """'cat dog mouse:mice polar_bear' -> [(singular, plural)]"""
    out = []
    for w in spec.split():
        s, _, p = w.partition(":")
        s = s.replace("_", " ")
        p = p.replace("_", " ") if p else (s[:-1] + "ies" if s.endswith("y") and s[-2] not in "aeiou" else
                                           s + "es" if s.endswith(("s", "sh", "ch", "x")) else s + "s")
        out.append((s, p))
    return out


def _a(s):
    return ("an " if s[0] in "aeiou" else "a ") + s


CATS = {
    "animal": dict(nouns=_nouns(
        "cat dog cow horse pig sheep:sheep goat duck chicken rabbit mouse:mice frog fish:fish bird owl eagle parrot "
        "penguin bee ant butterfly spider snail worm lion tiger bear wolf fox:foxes deer:deer elephant giraffe zebra "
        "monkey gorilla kangaroo koala panda camel hippo rhino crocodile snake turtle lizard whale dolphin shark "
        "octopus:octopuses crab seal squirrel hedgehog bat swan goose:geese donkey llama beaver otter raccoon "
        "moose:moose flamingo peacock ladybug dragonfly jellyfish:jellyfish starfish:starfish hamster turkey crow robin "
        "polar_bear sloth cheetah leopard ostrich seahorse"),
        patterns=["What does {a} eat?", "Where does {a} live?", "What sound does {a} make?", "Can {a} swim?",
                  "What color is {a}?", "How big is {a}?", "Tell me about {p}.", "Is {a} a good pet?",
                  "How many legs does {a} have?"]),
    "plant food": dict(nouns=_nouns(
        "apple banana orange grape strawberry cherry lemon pear peach plum watermelon pineapple mango:mangoes coconut "
        "carrot potato:potatoes tomato:tomatoes onion pea bean cucumber pumpkin corn:corn lettuce:lettuce cabbage pepper "
        "avocado blueberry raspberry kiwi melon apricot peanut walnut mushroom garlic:garlic olive radish:radishes beet "
        "celery:celery"),
        patterns=["What color is {a}?", "Is {a} good for you?", "How does {a} taste?", "Where do {p} grow?",
                  "What can you make with {p}?", "Do you like {p}?", "Tell me about {p}.",
                  "Is {a} a fruit or a vegetable?", "How big is {a}?"]),
    "made food": dict(nouns=[(w, w) for w in (
        "bread", "milk", "cheese", "butter", "honey", "rice", "soup", "pasta", "juice", "chocolate", "ice cream",
        "yogurt", "cereal", "jam", "popcorn", "salad", "tea", "sugar", "salt", "flour", "oatmeal", "noodles",
        "pizza", "cake")],
        patterns=["How is {s} made?", "What is {s} made from?", "Is {s} good for you?", "What does {s} taste like?",
                  "Where does {s} come from?", "Do you like {s}?", "Tell me about {s}."]),
    "thing": dict(nouns=_nouns(
        "ball car bike train boat plane bus:buses truck book pencil crayon chair table bed cup spoon fork clock kite "
        "umbrella hat shoe sock coat key door window lamp phone computer toothbrush:toothbrushes towel pillow blanket "
        "bucket shovel ladder hammer rope bell drum guitar piano balloon crown mirror wheel basket backpack map camera "
        "candle broom teddy_bear doll robot rocket tent bridge fridge oven bathtub"),
        patterns=["What is {a} for?", "What is {a} made of?", "How do you use {a}?", "Where do you keep {a}?",
                  "What color is {a}?", "Tell me about {p}.", "Who uses {a}?", "Is {a} heavy?"]),
    "place": dict(nouns=[(w, w) for w in (
        "school", "park", "farm", "beach", "forest", "library", "hospital", "zoo", "museum", "bakery", "supermarket",
        "playground", "garden", "kitchen", "airport", "train station", "fire station", "castle", "cave", "jungle",
        "island", "city", "village", "swimming pool", "circus", "aquarium", "post office", "restaurant", "toy shop",
        "bus stop")],
        patterns=["What do people do at the {s}?", "Who works at the {s}?", "What can you see at the {s}?",
                  "Why do people go to the {s}?", "What sounds can you hear at the {s}?", "Tell me about the {s}."]),
    "job": dict(nouns=_nouns(
        "doctor nurse teacher farmer baker chef firefighter police_officer pilot dentist vet builder artist singer "
        "dancer astronaut scientist mail_carrier bus_driver gardener fisherman:fishermen librarian painter mechanic "
        "sailor zookeeper judge waiter clown carpenter"),
        patterns=["What does {a} do?", "Where does {a} work?", "What does {a} wear?", "What tools does {a} use?",
                  "How do you become {a}?", "Why do we need {p}?", "Tell me about {p}."]),
}
# nature: (phrase, plural?, words that name it)
NATURE = [("the sun", 0, "sun"), ("the moon", 0, "moon"), ("the stars", 1, "star|stars"), ("rain", 0, "rain"),
          ("snow", 0, "snow"), ("the wind", 0, "wind"), ("clouds", 1, "cloud|clouds"), ("the sky", 0, "sky"),
          ("the sea", 0, "sea"), ("a river", 0, "river"), ("a rainbow", 0, "rainbow"), ("thunder", 0, "thunder"),
          ("lightning", 0, "lightning"), ("ice", 0, "ice"), ("fire", 0, "fire"), ("trees", 1, "tree|trees"),
          ("flowers", 1, "flower|flowers"), ("grass", 0, "grass"), ("leaves", 1, "leaf|leaves"),
          ("rocks", 1, "rock|rocks"), ("sand", 0, "sand"), ("mountains", 1, "mountain|mountains"),
          ("a volcano", 0, "volcano"), ("the desert", 0, "desert"), ("the ocean", 0, "ocean"), ("a lake", 0, "lake"),
          ("a waterfall", 0, "waterfall"), ("fog", 0, "fog"), ("the earth", 0, "earth"), ("winter", 0, "winter"),
          ("summer", 0, "summer"), ("spring", 0, "spring"), ("autumn", 0, "autumn|fall"), ("a storm", 0, "storm")]
NATURE_PATTERNS = ["What is {t}?", "Where {does} {t} come from?", "Why {is} {t} important?", "What color {is} {t}?",
                   "Tell me about {t}.", "Why do we need {t}?", "{Is} {t} hot or cold?"]
SMALL_TALK = [
    "Hello!", "Hi!", "Good morning!", "Good night!", "How are you?", "How are you today?", "What is your name?",
    "Who are you?", "What can you do?", "Do you like to play?", "What is your favorite color?",
    "What is your favorite animal?", "What is your favorite food?", "Tell me a joke.", "Tell me a short story.",
    "Can you sing a song?", "I am sad.", "I am happy!", "I am bored.", "I am tired.", "I am scared of the dark.",
    "Thank you!", "Will you be my friend?", "Do you have friends?", "Are you a robot?", "Where do you live?",
    "How old are you?", "What should I do today?", "Can you help me?", "I lost my toy.", "I have a new puppy!",
    "It is my birthday today!", "Why is the sky blue?", "Why do we sleep?", "Why do we have to brush our teeth?",
    "What is a friend?", "What makes you happy?", "Let's play a game!", "Goodbye!", "See you later!", "I love you!",
    "Can you count to five?", "What comes after Monday?", "What is two plus two?", "Do you like music?",
    "What is the biggest animal?", "What is the fastest animal?", "Can you tell me a riddle?",
    "What should I eat for lunch?", "I fell down and hurt my knee."]
SMALL_TALK_NEW = ["Good afternoon!", "How was your day?", "What do you like to eat?", "I am hungry.",
                  "Can we be friends?", "Do you like rain?", "I drew a picture today!", "What is your favorite game?"]


def all_questions():
    """[dict(q, cat, subject, words, pattern)] for every subject and pattern."""
    qs = []
    for cat, c in CATS.items():
        for s, p in c["nouns"]:
            words = sorted({s, p})
            for j, pat in enumerate(c["patterns"]):
                qs.append(dict(q=pat.format(a=_a(s), s=s, p=p), cat=cat, subject=s, words=words, pattern=j))
    for t, pl, w in NATURE:
        for j, pat in enumerate(NATURE_PATTERNS):
            q = pat.format(t=t, does="do" if pl else "does", is_="", **{"is": "are" if pl else "is",
                                                                         "Is": "Are" if pl else "Is"})
            qs.append(dict(q=q, cat="nature", subject=t, words=w.split("|"), pattern=j))
    return qs


def mentions(text, words):
    return re.search(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", text.lower()) is not None


def split_questions(qs, seed=0):
    """New subjects: a tenth of each kind's subjects, every pattern. New pairings: one pattern of every other subject.
    The rest are practice."""
    rng = random.Random(seed)
    by_cat = {}
    for q in qs:
        by_cat.setdefault(q["cat"], {}).setdefault(q["subject"], []).append(q)
    practice, new_pair, new_subj = [], [], []
    for cat, subs in by_cat.items():
        names = sorted(subs)
        held = set(rng.sample(names, max(1, round(0.1 * len(names)))))
        n_pat = len(next(iter(subs.values())))
        for name in names:
            if name in held:
                new_subj += subs[name]
                continue
            k = rng.randrange(n_pat)
            for q in subs[name]:
                (new_pair if q["pattern"] == k else practice).append(q)
    return practice, new_pair, new_subj


def swapped(q, pool, rng):
    """The same question about another subject of the same kind (a practice subject), and the same subject asked
    another of its kind's questions."""
    same_pat = [o for o in pool if o["cat"] == q["cat"] and o["pattern"] == q["pattern"] and o["subject"] != q["subject"]
                and not mentions(o["q"], q["words"]) and not mentions(q["q"], o["words"])]
    other_pat = [o for o in pool if o["cat"] == q["cat"] and o["pattern"] != q["pattern"]]
    o = rng.choice(same_pat)
    pat = rng.choice(sorted({x["pattern"] for x in other_pat}))
    tpl = (NATURE_PATTERNS if q["cat"] == "nature" else CATS[q["cat"]]["patterns"])[pat]
    if q["cat"] == "nature":
        pl = next(n[1] for n in NATURE if n[0] == q["subject"])
        q2 = tpl.format(t=q["subject"], does="do" if pl else "does", **{"is": "are" if pl else "is",
                                                                       "Is": "Are" if pl else "Is"})
    else:
        s, p = next((s, p) for s, p in CATS[q["cat"]]["nouns"] if s == q["subject"])
        q2 = tpl.format(a=_a(s), s=s, p=p)
    return dict(other_subject_q=o["q"], other_subject=o["subject"], other_subject_words=o["words"],
                other_pattern_q=q2)


def record(q, a):
    return f"Q: {q}\nA: {a}\n\n"


def context(q):
    return f"Q: {q}\nA:"


# ------------------------------------------------------------------------------------ the teacher
_SMART = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-",
                        "…": "...", "*": None, "#": None, "_": None})


def clean(t):
    t = t.translate(_SMART).replace("\n", " ")
    t = t.encode("ascii", "ignore").decode()
    t = re.sub(r"\s+", " ", t).strip()
    t = t[:MAX_ANS]
    m = max(t.rfind("."), t.rfind("!"), t.rfind("?"))
    if m < 0:
        return None
    t = t[:m + 1].strip()
    return t if len(t) >= 6 and "Q:" not in t and "A:" not in t else None


class Teacher:
    def __init__(self, dev="cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(TEACHER_DIR)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(TEACHER_DIR, dtype=torch.bfloat16,   # its own format;
                                                          # float16 overflowed in a trial (invalid sampling odds)
                                                          use_safetensors=True).to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def answer(self, questions, n=1, sample=False, seed=0, max_new=64):
        prompts = [self.tok.apply_chat_template([dict(role="system", content=SYSTEM), dict(role="user", content=q)],
                                                tokenize=False, add_generation_prompt=True) for q in questions]
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)
        torch.manual_seed(seed)
        kw = (dict(do_sample=True, temperature=0.7, top_p=0.9, num_return_sequences=n) if sample
              else dict(do_sample=False, temperature=None, top_p=None, top_k=None))
        out = self.model.generate(**enc, max_new_tokens=max_new, pad_token_id=self.tok.pad_token_id, **kw)
        texts = self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return [texts[i * n:(i + 1) * n] for i in range(len(questions))]


def make(limit=0, batch=16):
    """limit > 0: a trial on a few questions, written to qa_trial.txt / test_trial.json / corpus_trial.json."""
    t_start = time.perf_counter()
    text_path = TEXT if not limit else TEXT.with_name("qa_trial.txt")
    test_path = TESTSET if not limit else TESTSET.with_name("test_trial.json")
    qs = all_questions()
    practice, new_pair, new_subj = split_questions(qs)
    rng = random.Random(1)
    for q in new_pair + new_subj:
        q.update(swapped(q, practice, rng))
    if limit:
        practice, new_pair, new_subj = practice[:limit], new_pair[:limit // 4], new_subj[:limit // 4]
    talk_lines = [dict(q=s, cat="small talk", subject=None, words=[], pattern=-1) for s in SMALL_TALK]
    print(f"{len(qs)} questions: {len(practice)} practice, {len(new_pair)} new pairings, {len(new_subj)} new subjects; "
          f"{len(talk_lines)} small-talk lines (practice) and {len(SMALL_TALK_NEW)} new ones", flush=True)
    teacher = Teacher()
    WORK.mkdir(parents=True, exist_ok=True)

    recs, dropped = [], 0
    jobs = practice + talk_lines
    for i in range(0, len(jobs), batch):
        part = jobs[i:i + batch]
        n = SAMPLES if limit == 0 else 2
        n_each = [2 * n if q["cat"] == "small talk" else n for q in part]   # small talk: twice the samples
        got = teacher.answer([q["q"] for q in part], n=max(n_each), sample=True, seed=1000 + i)
        for q, answers, k in zip(part, got, n_each):
            for a in answers[:k]:
                a = clean(a)
                if a is None:
                    dropped += 1
                else:
                    recs.append(record(q["q"], a))
        if (i // batch) % 10 == 0:
            print(f"  practice {i + len(part)}/{len(jobs)} questions, {len(recs)} answers kept, {dropped} dropped, "
                  f"{(time.perf_counter() - t_start) / 60:.1f} min", flush=True)
    random.Random(2).shuffle(recs)

    tests = new_pair + new_subj + [dict(q=s, cat="small talk new", subject=None, words=[], pattern=-1)
                                   for s in SMALL_TALK_NEW]
    for i in range(0, len(tests), 2 * batch):
        part = tests[i:i + 2 * batch]
        for q, (a,) in zip(part, teacher.answer([q["q"] for q in part], n=1, sample=False)):
            q["answer"] = clean(a)
    tests = [q for q in tests if q["answer"]]
    for q in tests:
        q["set"] = ("new pairing" if q in new_pair else "new subject" if q in new_subj else "small talk new")
        q["teacher_names_subject"] = bool(q["words"]) and mentions(q["answer"], q["words"])
    test_text = "".join(record(q["q"], q["answer"]) for q in tests)
    text = "".join(recs) + test_text
    share = len(test_text) / len(text)
    assert limit or share < 0.045, f"the test text is {share:.1%} of the file; it must sit inside the held-out last 5%"
    text_path.write_text(text, encoding="utf-8", newline="\n")
    test_path.write_text(json.dumps(tests, indent=1), encoding="utf-8")
    summary = dict(practice_questions=len(practice), small_talk_lines=len(talk_lines), practice_answers=len(recs),
                   dropped_answers=dropped, test_questions=len(tests),
                   by_set={s: sum(q["set"] == s for q in tests) for s in ("new pairing", "new subject", "small talk new")},
                   text_chars=len(text), test_chars=len(test_text), test_share=round(share, 4),
                   teacher_names_subject_pct={s: round(100.0 * np.mean([q["teacher_names_subject"] for q in tests
                                                                         if q["set"] == s]), 1)
                                              for s in ("new pairing", "new subject")},
                   minutes=round((time.perf_counter() - t_start) / 60, 1), teacher=str(TEACHER_DIR.name),
                   system_prompt=SYSTEM, samples_per_question=SAMPLES, examples=recs[:12],
                   test_examples=[dict(q=q["q"], a=q["answer"], set=q["set"]) for q in tests[::max(1, len(tests) // 12)]])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("corpus.json" if not limit else "corpus_trial.json")).write_text(json.dumps(summary, indent=1),
                                                                               encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("examples", "test_examples")}), flush=True)
    for r in recs[:6]:
        print("  " + r.strip().replace("\n", " | "), flush=True)
    print("exit=0", flush=True)


# ------------------------------------------------------------------------------------ the students
def vocab_of_text():
    train_text, _ = split_text(load_text(TEXT))
    return Vocab.build(train_text, talk.VOCAB)


def circuit_ckpt(seed):
    return WORK / f"lang_answer_circuit_s{seed}.pt"


def gru_path(seed):
    return WORK / f"gru_s{seed}.pt"


def load_circuit(seed, dev):
    saved = torch.load(circuit_ckpt(seed), map_location=dev, weights_only=False)
    cfg = saved["config"]
    lm = CircuitLM(cfg["vocab"], cfg["nodes"], seed=cfg["seed"], device=dev)
    lm.load_state_dict(saved["model"])
    lm.eval()
    return lm, cfg


class CircuitStepper(talk.LMStepper):
    """talk.py's stepping (4 steps of 5 ms a character), with its own temperature."""

    def __init__(self, lm, B, dev, temp=ANSWER_TEMP):
        super().__init__(lm, B, dev)
        self.temp = temp

    def logits(self):
        return self.beta * self.v[:, -self.lm.V:]

    def probs(self):
        return torch.softmax(self.logits() / self.temp, dim=-1)


class GRUStepper:
    def __init__(self, model, B, dev, temp=ANSWER_TEMP):
        self.m, self.temp = model, temp
        self.h = torch.zeros(1, B, model.gru.hidden_size, device=dev)
        self.lg = torch.zeros(B, model.V, device=dev)

    def feed(self, ch, mask=None):
        o, h = self.m.gru(F.one_hot(ch, self.m.V).float()[:, None], self.h)
        lg = self.m.out(o[:, 0])
        if mask is None:
            self.h, self.lg = h, lg
        else:
            self.h = torch.where(mask[None, :, None], h, self.h)
            self.lg = torch.where(mask[:, None], lg, self.lg)

    def logits(self):
        return self.lg

    def probs(self):
        return torch.softmax(self.lg / self.temp, dim=-1)


def gru_main_kept(argv):
    """Run lang/baselines.py's main() unchanged, keeping the network it builds."""
    import lang.baselines as bl
    made = []

    class Kept(bl.GRULM):
        def __init__(self, V, H):
            super().__init__(V, H)
            made.append(self)

    keep_cls, keep_argv = bl.GRULM, sys.argv
    bl.GRULM, sys.argv = Kept, ["baselines.py"] + argv
    try:
        rc = bl.main()
    finally:
        bl.GRULM, sys.argv = keep_cls, keep_argv
    return rc, made[-1]


def load_gru(seed, dev):
    import lang.baselines as bl
    saved = torch.load(gru_path(seed), map_location=dev, weights_only=False)
    m = bl.GRULM(saved["V"], saved["H"]).to(dev)
    m.load_state_dict(saved["state"])
    m.eval()
    return m, saved


def left_pad(vocab, strings, dev, pad="\n"):
    n = max(len(s) for s in strings) + 1
    return torch.from_numpy(np.stack([vocab.encode(pad * (n - len(s)) + s) for s in strings])).to(dev)


@torch.no_grad()
def answer_bits(make_stepper, vocab, contexts, answers, dev):
    """Bits each answer costs (" " + answer + newline) after its context, one row per pair; also bits per char."""
    st = make_stepper(len(contexts))
    ids = left_pad(vocab, contexts, dev)
    for i in range(ids.shape[1]):
        st.feed(ids[:, i])
    tg = [vocab.encode(" " + a + "\n") for a in answers]
    T = max(len(t) for t in tg)
    tgt = torch.zeros(len(tg), T, dtype=torch.long, device=dev)
    msk = torch.zeros(len(tg), T, dtype=torch.bool, device=dev)
    for r, t in enumerate(tg):
        tgt[r, :len(t)] = torch.from_numpy(t).to(dev)
        msk[r, :len(t)] = True
    total = torch.zeros(len(tg), dtype=torch.float64, device=dev)
    for j in range(T):
        lp = torch.log_softmax(st.logits().double(), -1)
        total -= torch.where(msk[:, j], lp.gather(1, tgt[:, j:j + 1])[:, 0], torch.zeros_like(total))
        st.feed(tgt[:, j])
    bits = (total / math.log(2.0)).cpu().numpy()
    return bits, bits / np.array([len(t) for t in tg])


@torch.no_grad()
def generate(make_stepper, vocab, contexts, dev, gen, n_chars=ANSWER_CHARS):
    """Each row's answer: characters picked one at a time (fed back in) until the line break."""
    st = make_stepper(len(contexts))
    ids = left_pad(vocab, contexts, dev)
    for i in range(ids.shape[1]):
        st.feed(ids[:, i])
    nl = int(vocab.encode("\n")[0])
    out = torch.full((len(contexts), n_chars), nl, dtype=torch.long, device=dev)
    done = torch.zeros(len(contexts), dtype=torch.bool, device=dev)
    for j in range(n_chars):
        ch = torch.multinomial(st.probs(), 1, generator=gen)[:, 0]
        ch = torch.where(done, torch.full_like(ch, nl), ch)
        out[:, j] = ch
        done = done | (ch == nl)
        if bool(done.all()):
            break
        st.feed(ch, ~done)
    return [vocab.decode(row.tolist()).split("\n")[0].strip() for row in out.cpu()]


def run_test(kind, seed, dev):
    tests = json.loads(TESTSET.read_text(encoding="utf-8"))
    vocab = vocab_of_text()
    if kind == "circuit":
        lm, cfg = load_circuit(seed, dev)
        mk = lambda B: CircuitStepper(lm, B, dev)  # noqa: E731
    else:
        m, cfg = load_gru(seed, dev)
        cfg = dict(H=cfg["H"], V=cfg["V"], name=cfg.get("name"))
        mk = lambda B: GRUStepper(m, B, dev)  # noqa: E731
    gen = torch.Generator(device=dev).manual_seed(9100 + seed)
    res = dict(name=f"answer_{kind}_s{seed}", kind=kind, seed=seed, config=cfg, temperature=ANSWER_TEMP, sets={})
    for sname in ("new pairing", "new subject"):
        T = [q for q in tests if q["set"] == sname]
        own, own_pc = answer_bits(mk, vocab, [context(q["q"]) for q in T], [q["answer"] for q in T], dev)
        oth, oth_pc = answer_bits(mk, vocab, [context(q["other_subject_q"]) for q in T], [q["answer"] for q in T], dev)
        opa, opa_pc = answer_bits(mk, vocab, [context(q["other_pattern_q"]) for q in T], [q["answer"] for q in T], dev)
        got = generate(mk, vocab, [context(q["q"]) for q in T], dev, gen)
        ctl = generate(mk, vocab, [context(q["other_subject_q"]) for q in T], dev, gen)
        named = [mentions(a, q["words"]) for a, q in zip(got, T)]
        named_ctl = [mentions(a, q["words"]) for a, q in zip(ctl, T)]
        named_other = [mentions(a, q["other_subject_words"]) for a, q in zip(ctl, T)]
        res["sets"][sname] = dict(
            n=len(T),
            own_question_cheaper_than_other_subject_pct=round(100.0 * float(np.mean(own < oth)), 2),
            own_question_cheaper_than_other_pattern_pct=round(100.0 * float(np.mean(own < opa)), 2),
            bits_per_char_own=round(float(np.mean(own_pc)), 4), bits_per_char_other_subject=round(float(np.mean(oth_pc)), 4),
            bits_per_char_other_pattern=round(float(np.mean(opa_pc)), 4),
            names_subject_pct=round(100.0 * float(np.mean(named)), 2),
            names_subject_when_asked_about_another_pct=round(100.0 * float(np.mean(named_ctl)), 2),
            names_the_other_subject_when_asked_about_it_pct=round(100.0 * float(np.mean(named_other)), 2),
            teacher_names_subject_pct=round(100.0 * float(np.mean([q["teacher_names_subject"] for q in T])), 2),
            examples=[dict(q=q["q"], circuit=a, teacher=q["answer"]) for q, a in zip(T[:15], got[:15])])
    talks = [q for q in tests if q["set"] == "small talk new"]
    lines = [dict(q=s, practised=True) for s in SMALL_TALK[:8]] + [dict(q=q["q"], practised=False, teacher=q["answer"])
                                                                   for q in talks]
    said = generate(mk, vocab, [context(x["q"]) for x in lines], dev, gen)
    for x, a in zip(lines, said):
        x["said"] = a
    res["small_talk"] = lines
    if kind == "circuit":                                          # the answers' bits at 8 steps a character (reported)
        T = [q for q in tests if q["set"] == "new pairing"]
        talk.LM_STEPS = 8
        try:
            own8, pc8 = answer_bits(mk, vocab, [context(q["q"]) for q in T], [q["answer"] for q in T], dev)
        finally:
            talk.LM_STEPS = 4
        res["new_pairing_bits_per_char_at_8_steps"] = round(float(np.mean(pc8)), 4)
    OUT.joinpath("test").mkdir(parents=True, exist_ok=True)
    (OUT / "test" / f"answer_{kind}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for sname, s in res["sets"].items():
        print(f"[{kind} s{seed}] {sname}: " + json.dumps({k: v for k, v in s.items() if k != "examples"}), flush=True)
    for e in res["sets"]["new pairing"]["examples"][:6]:
        print(f"  Q: {e['q']}\n  A: {e['circuit']}", flush=True)
    print("exit=0", flush=True)


def run_speak(seed, dev):
    tests = json.loads(TESTSET.read_text(encoding="utf-8"))
    vocab = vocab_of_text()
    lm, cfg = load_circuit(seed, dev)
    _, typist = talk.load_typist("circuit", seed, dev)
    rows = [q for q in tests if q["set"] == "new pairing"][:24] + [q for q in tests if q["set"] == "small talk new"]
    ids = left_pad(vocab, [context(q["q"]) for q in rows], dev)
    gen = torch.Generator(device=dev).manual_seed(7300 + seed)
    stepper = CircuitStepper(lm, len(rows), dev)
    r = talk.closed_loop(stepper, typist, ids, SPEAK_BEATS, dev, gen)
    sc = talk.score_loop(r, SPEAK_BEATS)
    keys, want = r["keys"].cpu().numpy(), r["want"].cpu().numpy()
    out = []
    for i, q in enumerate(rows):
        got = [talk.char_of(int(k)) for k in keys[i] if k >= 0]
        meant = [talk.char_of(int(w)) for k, w in zip(keys[i], want[i]) if k >= 0]
        typed, chosen = vocab.decode(got), vocab.decode(meant)
        first_key = next((t for t, k in enumerate(keys[i]) if k >= 0), None)
        nl = typed.find("\n")
        out.append(dict(q=q["q"], set=q["set"], typed_answer=(typed[:nl] if nl >= 0 else typed).strip(),
                        chosen_answer=chosen.split("\n")[0].strip(), answer_finished=nl >= 0,
                        seconds_to_first_key=None if first_key is None else round(first_key * 0.02, 2),
                        names_subject=bool(q["words"]) and mentions(typed[:nl] if nl >= 0 else typed, q["words"])))
    tag = "" if talk.LAYOUT == "rank" else f"_{talk.LAYOUT}"
    res = dict(name=f"speak_circuit_s{seed}{tag}", seed=seed, layout=talk.LAYOUT, beats=SPEAK_BEATS,
               temperature=ANSWER_TEMP, score=sc,
               answers_finished_pct=round(100.0 * np.mean([o["answer_finished"] for o in out]), 1), rows=out)
    OUT.joinpath("speak").mkdir(parents=True, exist_ok=True)
    (OUT / "speak" / f"speak_circuit_s{seed}{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[speak s{seed}] {json.dumps(sc)}", flush=True)
    for o in out[:4] + out[-3:]:
        print(f"  Q: {o['q']}\n  typed: {o['typed_answer']}", flush=True)
    print("exit=0", flush=True)


def chat(seed, dev, line, temp):
    vocab = vocab_of_text()
    lm, _ = load_circuit(seed, dev)
    gen = torch.Generator(device=dev).manual_seed(int(time.time()))
    st = CircuitStepper(lm, 1, dev, temp)
    typist = talk.load_typist("circuit", seed, dev)[1] if line else None
    st.feed(torch.tensor(vocab.encode("\n"), device=dev))
    print(f"The answering circuit (seed {seed}, {lm.n} nodes). Type a question; an empty line ends.")
    while True:
        try:
            q = input("you: ").strip()
        except EOFError:
            break
        if not q:
            break
        ids = torch.from_numpy(vocab.encode(context(q))).to(dev)
        for c in ids:
            st.feed(c[None])
        if typist is None:
            nl, said = int(vocab.encode("\n")[0]), []
            for _ in range(ANSWER_CHARS):
                ch = torch.multinomial(st.probs(), 1, generator=gen)[:, 0]
                st.feed(ch)
                if int(ch) == nl:
                    break
                said.append(int(ch))
            print("circuit: " + vocab.decode(said).strip())
        else:
            r = talk.closed_loop(st, typist, torch.zeros(1, 0, dtype=torch.long, device=dev), SPEAK_BEATS, dev, gen)
            got = [talk.char_of(int(k)) for k in r["keys"][0].cpu().numpy() if k >= 0]
            typed = vocab.decode(got)
            print("circuit, through the frequency line: " + typed.split("\n")[0].strip()
                  + f"   ({talk.score_loop(r, SPEAK_BEATS)['keys_per_second']} keys a second)")
        st.feed(torch.tensor(vocab.encode("\n"), device=dev))


# ------------------------------------------------------------------------------------ checks and digest
def selftest():
    ok = True

    def check(label, cond, note=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"selftest {'ok  ' if cond else 'FAIL'} {label} {note}", flush=True)

    qs = all_questions()
    practice, new_pair, new_subj = split_questions(qs)
    pq = {q["q"] for q in practice}
    check("every question is different", len({q["q"] for q in qs}) == len(qs), f"({len(qs)} questions)")
    check("no held-out question is practised", not (pq & {q["q"] for q in new_pair + new_subj}))
    ps = {(q["cat"], q["subject"]) for q in practice}
    pp = {(q["cat"], q["pattern"]) for q in practice}
    check("every new pairing's subject and pattern are both practised (never together)",
          all((q["cat"], q["subject"]) in ps and (q["cat"], q["pattern"]) in pp for q in new_pair))
    check("no new subject is asked about in practice", not any(mentions(p["q"], q["words"]) for q in new_subj
                                                               for p in practice if p["cat"] == q["cat"]))
    check("the split is about 80 / 10 / 10", 0.7 < len(practice) / len(qs) < 0.85,
          f"({len(practice)} / {len(new_pair)} / {len(new_subj)})")
    rng = random.Random(1)
    sw = [swapped(q, practice, rng) for q in new_pair[:60]]
    check("the other-subject question differs only in its subject, and does not name the asked subject",
          all(s["other_subject_q"] != q["q"] and not mentions(s["other_subject_q"], q["words"])
              for s, q in zip(sw, new_pair)))
    check("naming is by whole word: 'ant' is not in 'giant plant', 'mice' names a mouse",
          not mentions("A giant plant.", ["ant", "ants"]) and mentions("Mice eat cheese.", ["mouse", "mice"]))
    check("answers are cut at their last full stop and kept ASCII", clean("Cats eat fish’s food. And then") ==
          "Cats eat fish's food." and clean("no stop here") is None)

    # the scoring, with made-up steppers on a made-up vocabulary
    vocab = Vocab(list(" abcdefghijklmnopqrstuvwxyzQA:.?\n"))
    V = vocab.size

    class Flat:                                                    # knows nothing: every character equally likely
        def __init__(self, B):
            self.B = B

        def feed(self, ch, mask=None):
            pass

        def logits(self):
            return torch.zeros(self.B, V)

    bits, pc = answer_bits(Flat, vocab, ["Q: hi?\nA:", "Q: a?\nA:"], ["ab.", "abcd."], "cpu")
    check("an answer costs log2(V) bits a character when nothing is known", np.allclose(pc, math.log2(V)),
          f"({pc.round(4).tolist()} vs {math.log2(V):.4f})")

    class Knows:                                                   # has the answer by heart: costs nothing
        script = " ab.\n"

        def __init__(self, B):
            self.t, self.B, self.started, self.prev = 0, B, False, None

        def feed(self, ch, mask=None):
            c = int(ch[0])
            if self.started:
                self.t += 1
            elif c == int(vocab.encode(":")[0]) and self.prev == int(vocab.encode("A")[0]):
                self.started = True                                # the answer starts after "A:"
            self.prev = c

        def logits(self):
            lg = torch.full((self.B, V), -60.0)
            if self.started and self.t < len(self.script):
                lg[:, int(vocab.encode(self.script[self.t])[0])] = 60.0
            return lg

        def probs(self):
            return torch.softmax(self.logits(), -1)

    bits, _ = answer_bits(Knows, vocab, ["Q: hi?\nA:"], ["ab."], "cpu")
    check("an answer known by heart costs nothing", float(bits[0]) < 1e-6, f"({float(bits[0]):.2e} bits)")
    said = generate(Knows, vocab, ["Q: hi?\nA:"], "cpu", torch.Generator().manual_seed(0))
    check("an answer is written until its line break", said == ["ab."], f"({said})")

    # baselines.py, run unchanged, keeps its network: the kept GRU scores as baselines.py's own results say
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tiny = Path(tmp) / "tiny.txt"
        tiny.write_text("".join(record(q["q"], "It is a nice thing to see.") for q in qs), encoding="utf-8")
        rc, model = gru_main_kept(["--text", str(tiny), "--name", "selftest", "--match-nodes", "128", "--passes", "1",
                                   "--max-updates", "3", "--batch", "8", "--eval-chars", "4000", "--out-dir", tmp,
                                   "--device", "cpu", "--seed", "1"])
        saved = json.loads((Path(tmp) / "lang_selftest.json").read_text())
        import lang.baselines as bl
        tr, held = split_text(load_text(tiny))
        vb = Vocab.build(tr, 64)
        again = bl.evaluate(model, vb.encode(held)[:4000], "cpu")
        check("baselines.py's network is kept, unchanged by the keeping", rc == 0 and bl.GRULM.__name__ == "GRULM"
              and abs(again - saved["held_out_bits"]) < 1e-9, f"({again:.6f} vs {saved['held_out_bits']:.6f})")
    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


def digest(folder=OUT):
    folder = Path(folder)
    lm = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "lm").glob("lang_*.json"))}
    tests = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "test").glob("answer_*.json"))}
    speaks = {p.stem: json.loads(p.read_text()) for p in sorted((folder / "speak").glob("speak_*.json"))}
    S = (1, 2, 3)
    print("held-out bits per character (floor = letter pairs)")
    circ, ceil, floor = [], [], []
    for s in S:
        c = lm.get(f"lang_answer_circuit_s{s}")
        gs = [lm.get(f"lang_answer_gru_s{s}_lr{t}") for t in ("002", "005")]
        gs = [g for g in gs if g]
        cb = c["held_out_bits"] if c and "held_out_by_steps_per_char" in c else None
        gb = min(g["held_out_bits"] for g in gs) if len(gs) == 2 else None
        fl = (c or (gs[0] if gs else {})).get("floor", {}).get("letter_pairs")
        circ.append(cb), ceil.append(gb), floor.append(fl)
        e8 = c["held_out_by_steps_per_char"].get("8") if cb is not None else None
        print(f"  seed {s}: circuit {cb}  (8 steps {e8})  GRU {gb}  floor {fl}")
    have = lambda v: all(x is not None for x in v)  # noqa: E731
    print("\nmarks (seeds 1, 2, 3)")
    if have(circ) and have(floor):
        print(f"  A1, below the letter-pair floor: {'PASS' if all(c < f for c, f in zip(circ, floor)) else 'FAIL'}")
    if have(circ) and have(floor) and have(ceil):
        closed = [(f - c) / (f - g) for c, g, f in zip(circ, ceil, floor)]
        print(f"  A2, half the gap closed: {[round(x, 3) for x in closed]} -> "
              f"{'PASS' if all(x >= 0.5 for x in closed) else 'FAIL'}")
    for kind in ("circuit", "gru"):
        rows = [tests.get(f"answer_{kind}_s{s}") for s in S]
        if not have(rows):
            continue
        a3 = [r["sets"]["new pairing"]["own_question_cheaper_than_other_subject_pct"] for r in rows]
        nm = [r["sets"]["new pairing"]["names_subject_pct"] for r in rows]
        ct = [r["sets"]["new pairing"]["names_subject_when_asked_about_another_pct"] for r in rows]
        lab = "" if kind == "circuit" else " (GRU, reported)"
        print(f"  A3{lab}, own question cheaper in 75%: {a3} -> {'PASS' if all(x >= 75 for x in a3) else 'FAIL'}")
        print(f"  A4{lab}, names the subject in 50% and 3x the control: {nm} vs {ct} -> "
              f"{'PASS' if all(n >= 50 and n >= 3 * c for n, c in zip(nm, ct)) else 'FAIL'}")
        ns = [r["sets"]["new subject"]["names_subject_pct"] for r in rows]
        print(f"     new subjects named{lab}: {ns}; teacher names the subject in "
              f"{rows[0]['sets']['new pairing']['teacher_names_subject_pct']}% (new pairings)")
    sp = [speaks.get(f"speak_circuit_s{s}") for s in S]
    if have(sp):
        kc = [x["score"]["keys_as_chosen_pct"] for x in sp]
        ks = [x["score"]["keys_per_second"] for x in sp]
        print(f"  A5, through the line: keys as chosen {kc}, keys a second {ks} -> "
              f"{'PASS' if all(a >= 98 and b >= 3.3 for a, b in zip(kc, ks)) else 'FAIL'}")
    sk = [speaks.get(f"speak_circuit_s{s}_skip_top") for s in S]
    if any(sk):
        print("  reported apart, not counted for A5 (layout skip_top, added after the typists finished: the top key, "
              "which no circuit typist reaches, carries the rarest symbol): "
              + "; ".join(f"s{s}: {x['score']['keys_as_chosen_pct']}% as chosen, {x['score']['keys_per_second']} keys/s, "
                          f"{x['answers_finished_pct']}% of answers finished" for s, x in zip(S, sk) if x))
    return 0


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "selftest":
        sys.exit(selftest())
    if cmd == "digest":
        sys.exit(digest(sys.argv[2] if len(sys.argv) > 2 else OUT))
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("make", "circuit", "gru", "test", "speak", "chat"))
    ap.add_argument("--after-story", action="store_true",
                    help="circuit: start only once the story test's three language circuits are finished (card memory)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--kind", default="circuit", choices=("circuit", "gru"))
    ap.add_argument("--lr", default="0.002")
    ap.add_argument("--passes", default="10")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--line", action="store_true")
    ap.add_argument("--temp", type=float, default=ANSWER_TEMP)
    ap.add_argument("--wait", action="store_true", help="test/speak: wait until the networks are finished")
    ap.add_argument("--layout", default=None, choices=("rank", "skip_top"),
                    help="keys for the frequency line (talk.py); speak defaults to the registered 'rank', chat to "
                         "'skip_top', the layout every circuit typist can type")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    o = ap.parse_args()
    dev = o.device
    talk.LAYOUT = o.layout or ("skip_top" if o.cmd == "chat" else "rank")
    def finished(p):
        return p.exists() and "held_out_by_steps_per_char" in json.loads(p.read_text())

    if o.cmd in ("circuit", "gru"):
        while not (OUT / "corpus.json").exists():                 # the teacher's text is written last by make
            time.sleep(30)
    if o.cmd == "make":
        make(o.limit)
    elif o.cmd == "circuit":                                       # lang/train.py itself, unchanged
        if o.after_story:
            while not all(finished(talk.OUT / "lm" / f"lang_talk_circuit_s{s}.json") for s in (1, 2, 3)):
                time.sleep(30)
        cmd = [sys.executable, "-I", "-B", "-u", str(HERE.parents[1] / "lang" / "train.py"), "--text", str(TEXT),
               "--name", f"answer_circuit_s{o.seed}", "--nodes", "1024", "--seed", str(o.seed), "--passes", o.passes,
               "--out-dir", str(OUT / "lm"), "--ckpt-dir", str(WORK), "--device", dev]
        print(f"{time.strftime('%H:%M:%S')} starting: {' '.join(cmd[4:])}", flush=True)
        sys.exit(subprocess.call(cmd))
    elif o.cmd == "gru":
        tag = o.lr.replace("0.", "")
        name = f"answer_gru_s{o.seed}_lr{tag}"
        rc, model = gru_main_kept(["--text", str(TEXT), "--name", name, "--match-nodes", "1024", "--seed", str(o.seed),
                                   "--lr", o.lr, "--passes", o.passes, "--out-dir", str(OUT / "lm"), "--device", dev])
        torch.save(dict(state=model.state_dict(), V=model.V, H=model.gru.hidden_size, name=name),
                   WORK / f"gru_s{o.seed}_lr{tag}.pt")
        print("exit=0", flush=True)
    else:
        if o.wait:
            def ready():
                c = OUT / "lm" / f"lang_answer_circuit_s{o.seed}.json"
                ok = c.exists() and "held_out_by_steps_per_char" in json.loads(c.read_text())
                if o.cmd == "test" and o.kind == "gru":
                    ok = all((WORK / f"gru_s{o.seed}_lr{t}.pt").exists() for t in ("002", "005"))
                if o.cmd == "speak":
                    ok = ok and talk.typist_path("circuit", o.seed).exists()
                return ok
            while not ready():
                time.sleep(30)
        if o.cmd == "test":
            if o.kind == "gru":                                    # the better of the two learning rates
                best = min(("002", "005"), key=lambda t: json.loads(
                    (OUT / "lm" / f"lang_answer_gru_s{o.seed}_lr{t}.json").read_text())["held_out_bits"])
                p = WORK / f"gru_s{o.seed}.pt"
                p.write_bytes((WORK / f"gru_s{o.seed}_lr{best}.pt").read_bytes())
            run_test(o.kind, o.seed, dev)
        elif o.cmd == "speak":
            run_speak(o.seed, dev)
        else:
            chat(o.seed, dev, o.line, o.temp)


if __name__ == "__main__":
    main()
