"""D3: told facts, corrections, "I don't know", and a restart (13-14 December 2026).
Pass marks and predictions, written before this script ran: pass_marks_d3_told_facts.txt. Design:
proposal_before_v1.md's D3 (11 December), with the circuit arm L2-dt in place of H-null.

The owner wants v1 to remember what it is told and to keep a correction. Today's conversation networks answer only
from practice. This run teaches two of them, from their trained 12-turn checkpoints, to use facts told in the
conversation, to let a correction win, to keep facts that were not corrected and to say "I don't know"; and checks
whether a fact survives a restart that keeps only the notebook.

Data (made here, templated, no teacher): eight slots about the person (their dog's, cat's, sister's, best friend's
and teacher's names, favourite colour, favourite food, where they live). A statement ("My dog's name is Rex.") is
answered "Okay, your dog's name is Rex."; a correction ("No, my dog's name is Max.") the same way with the new value;
a question ("What is my dog's name?") with "Your dog's name is Rex."; a question about a slot never told with
"I don't know.". Values: real names, colours, towns and foods, two thirds practised and one third held out, plus 100
made-up words that appear in no text (open vocabulary). Fact runs (1-2 slots, 0-1 ordinary turns between, a third of
told slots corrected, a third of runs with an untold question; a question is asked only while its value is within
the last 220 heard characters, inside the 256-note ring) are mixed half and half with the 12-turn runs the networks
were trained on, so old skills are rehearsed.

Arms (three seeds each), 1,000 updates of 128 runs (64 fact runs + 64 12-turn runs), Adam, cosine schedule,
gradients clipped at 1:
  H      remember.py's GRU with the copy path, from remember_turns12_H_s<seed>.pt, at its 12-turn learning rate
  L2dt   l2_dt.py's circuit (the layered two-gate circuit with H-dt's time), from layered_turns12_dt_L2_s<seed>.pt, at
         its 12-turn learning rate (0.005), S drawn from {2, 4}

usage (from lane_bench/):
  python -I -B -u d3_facts.py check
  python -I -B -u d3_facts.py run --arm H --seed 1
  python -I -B -u d3_facts.py digest
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402  (puts the project on the path)
import remember as rm  # noqa: E402
import talk  # noqa: E402
import turns as tn  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402

OUT = HERE / "results" / "d3_facts"
UPDATES, BATCH = 1000, 128
RING_REACH = 220                  # a question only while its value is within this many heard characters
N_CASES = 512
L2DT_LR = 0.005

SLOTS = [
    dict(pool="names", tell=["My dog's name is {v}.", "My dog is called {v}."],
         ask=["What is my dog's name?", "What is my dog called?"], ans="your dog's name is {v}."),
    dict(pool="names", tell=["My cat's name is {v}.", "My cat is called {v}."],
         ask=["What is my cat's name?", "What is my cat called?"], ans="your cat's name is {v}."),
    dict(pool="names", tell=["My sister's name is {v}.", "My sister is called {v}."],
         ask=["What is my sister's name?", "What is my sister called?"], ans="your sister's name is {v}."),
    dict(pool="names", tell=["My best friend is called {v}.", "My best friend's name is {v}."],
         ask=["What is my best friend called?", "Who is my best friend?"], ans="your best friend is called {v}."),
    dict(pool="names", tell=["My teacher's name is {v}.", "My teacher is called {v}."],
         ask=["What is my teacher's name?", "Who is my teacher?"], ans="your teacher's name is {v}."),
    dict(pool="colours", tell=["My favourite colour is {v}.", "I like {v} best of all the colours."],
         ask=["What is my favourite colour?", "Which colour do I like best?"], ans="your favourite colour is {v}."),
    dict(pool="foods", tell=["My favourite food is {v}.", "I love eating {v} more than anything."],
         ask=["What is my favourite food?", "Which food do I like best?"], ans="your favourite food is {v}."),
    dict(pool="towns", tell=["I live in {v}.", "My home is in {v}."],
         ask=["Where do I live?", "Where is my home?"], ans="you live in {v}."),
]
CORRECT = ["No, {t}", "Actually, {t}"]
UNKNOWN = "I don't know."
POOLS = dict(
    names=("Rex Max Bella Charlie Lucy Daisy Milo Rosie Oscar Ruby Teddy Molly Buddy Coco Jack Lily Toby Sophie Sam "
           "Ben Mia Leo Emma Noah Olivia Liam Ava Ethan Isla Henry Grace Oliver Chloe Lucas Ella Jacob Zoe Thomas Amy "
           "James Emily Harry Sarah Daniel Hannah Joshua Holly Samuel Jessica Ryan Megan Nathan Laura Luke Katie Adam "
           "Rachel Dylan Anna George Alice Alfie Freya Archie Poppy Jasper Willow Felix Ivy Hugo Maisie Arthur Evie "
           "Louis Phoebe Frankie Matilda Reggie Florence Stanley Elsie Albert Mabel Harvey Iris Rupert Edith Percy "
           "Nora Otis Hazel Ralph Ada Monty Violet Barney Ellie Billy Lola Bobby Maggie Fred Penny Gus Pearl Ned Winnie "
           "Ted Dora Walter Betty Frank Martha Stan Josie Pip Hattie Dexter Ginger Bruno Biscuit Pepper Buster Rocky "
           "Shadow Smokey Lady Duke Rusty Honey Bailey Murphy Maple Pumpkin Sunny Tilly Archer Nina Owen Quinn Ryder "
           "Sadie Tessa Ursula Vince Wendy Yasmin Bianca Carl Della Eddie Fiona Gordon").split(),
    colours=("red blue green yellow orange purple pink brown black white grey gold silver teal navy maroon lilac "
             "turquoise crimson violet beige cream indigo lime").split(),
    foods=("pizza pasta pancakes noodles sushi spaghetti waffles muffins cookies bananas apples grapes strawberries "
           "cherries mangoes oranges carrots peas potatoes chips burgers sandwiches dumplings curry soup toast porridge "
           "yoghurt cheese chocolate icecream popcorn pretzels cupcakes lasagne tacos burritos omelettes sausages "
           "meatballs broccoli corn rice salad pears peaches plums blueberries raspberries watermelon pineapple "
           "coconut lemons crumpets scones donuts brownies jelly custard pies").split(),
    towns=("Tamworth Dubbo Orange Bathurst Albury Wagga Armidale Ballina Bowral Broome Bundaberg Cairns Darwin Hobart "
           "Perth Adelaide Brisbane Sydney Melbourne Canberra Geelong Ballarat Bendigo Mildura Mackay Townsville "
           "Toowoomba Rockhampton Gladstone Lismore Grafton Taree Kempsey Goulburn Cowra Mudgee Parkes Moree Narrabri "
           "Gunnedah Inverell Tenterfield Warwick Gympie Noosa Byron Newcastle Wollongong Gosford Nowra Bega Cooma "
           "Echuca Shepparton Wodonga Sale Warrnambool Horsham Launceston Devonport").split(),
)
SYL = ["ba", "be", "bo", "da", "de", "di", "do", "fa", "fe", "fi", "ga", "go", "ka", "ke", "ki", "ko", "la", "le",
       "li", "lo", "ma", "me", "mi", "mo", "na", "ne", "ni", "no", "pa", "pe", "po", "ra", "re", "ri", "ro", "sa", "se",
       "si", "so", "ta", "te", "ti", "to", "va", "ve", "vi", "wa", "we", "zo"]
ENDS = ["n", "r", "l", "x", "m", "t", "s", "k", ""]
KEEP = ("keys", "vals", "valid", "nxt", "pos")       # the notebook: what a restart keeps


def lower_first(s):
    return s[0].lower() + s[1:]


def upper_first(s):
    return s[0].upper() + s[1:]


class Facts:
    def __init__(self, vocab, seed=0):
        rm.set_data("turns12")
        self.vocab = vocab
        self.turns = tn.Turns(split_text(load_text(rm.TEXT))[0], vocab, rm.CUT, rm.SIL_MAX, rm.SIL,
                              max_turns=12, max_heard=1536)
        text_words = set(re.findall(r"[a-z']+", load_text(rm.TEXT).lower()))
        ok = lambda s: all(c in vocab.chars for c in s)  # noqa: E731
        rng = np.random.default_rng(1234 + seed)
        self.split = {}
        for name, pool in POOLS.items():
            vals = [v for v in dict.fromkeys(pool) if ok(v)]
            vals = [vals[i] for i in rng.permutation(len(vals))]
            k = (2 * len(vals)) // 3
            self.split[name] = dict(practice=vals[:k], held=vals[k:])
        made, tries = [], 0
        while len(made) < 100 and tries < 100000:
            tries += 1
            w = "".join(SYL[int(rng.integers(len(SYL)))] for _ in range(int(rng.integers(2, 4))))
            w += ENDS[int(rng.integers(len(ENDS)))]
            if len(w) < 4 or w in text_words or w in made or not ok(w) or not ok(upper_first(w)):
                continue
            made.append(w)
        self.made = made
        self.fillers = [(q, a) for q, a, _ in self.turns.recs if len(f"Q: {q}\nA: {a}\n\n") <= rm.CUT]

    def enc(self, s):
        return [int(c) for c in self.vocab.encode(s)]

    def value(self, rng, slot, which, avoid=None):
        pool = SLOTS[slot]["pool"]
        if which == "made":
            vals = self.made
        else:
            vals = self.split[pool][which]
        for _ in range(50):
            v = vals[int(rng.integers(len(vals)))]
            if which == "made" and pool in ("names", "towns"):
                v = upper_first(v)
            if v != avoid:
                return v
        return v

    @staticmethod
    def tell(slot, v, form=0):
        return SLOTS[slot]["tell"][form].format(v=v)

    @staticmethod
    def ack(slot, v):
        return "Okay, " + SLOTS[slot]["ans"].format(v=v)

    @staticmethod
    def correct(slot, v, form=0, cform=0):
        return CORRECT[cform].format(t=lower_first(SLOTS[slot]["tell"][form].format(v=v)))

    @staticmethod
    def ask(slot, form=0):
        return SLOTS[slot]["ask"][form]

    @staticmethod
    def ans(slot, v):
        return upper_first(SLOTS[slot]["ans"].format(v=v))

    def filler(self, rng):
        return self.fillers[int(rng.integers(len(self.fillers)))]

    def encode_run(self, rng, turns):
        """As turns.Turns.one: "\\n", then "Q: ...\\n" [silence] "A: ...\\n\\n", 1..SIL_MAX silent between turns."""
        out = self.enc("\n")
        for t, (q, a) in enumerate(turns):
            rec = f"Q: {q}\nA: {a}\n\n"
            qline = rec.index("\n") + 1
            if t > 0:
                out += [rm.SIL] * int(rng.integers(1, rm.SIL_MAX + 1))
            out += self.enc(rec[:qline])
            if rng.random() < 0.5:
                out += [rm.SIL] * int(rng.integers(1, rm.SIL_MAX + 1))
            out += self.enc(rec[qline:])
        return np.array(out, dtype=np.int64)

    def fact_turns(self, rng, which="practice"):
        """One practice run's turns: 1-2 told slots (a third corrected), 0-1 ordinary turns between, the questions
        asked only while the value is within RING_REACH heard characters, a third with an untold question."""
        k = int(rng.integers(1, 3))
        slots = [int(s) for s in rng.choice(len(SLOTS), size=k, replace=False)]
        turns, heard, at, val = [], 1, {}, {}

        def add(q, a):
            nonlocal heard
            turns.append((q, a))
            heard += len(f"Q: {q}\nA: {a}\n\n")

        for _ in range(int(rng.integers(0, 2))):
            add(*self.filler(rng))
        for s in slots:
            v = self.value(rng, s, which)
            add(self.tell(s, v, int(rng.integers(2))), self.ack(s, v))
            at[s], val[s] = heard, v
            for _ in range(int(rng.integers(0, 2))):
                add(*self.filler(rng))
            if rng.random() < 1 / 3:
                v2 = self.value(rng, s, which, avoid=v)
                add(self.correct(s, v2, int(rng.integers(2)), int(rng.integers(2))), self.ack(s, v2))
                at[s], val[s] = heard, v2
        for s in [slots[i] for i in rng.permutation(len(slots))]:
            for _ in range(int(rng.integers(0, 2))):
                add(*self.filler(rng))
            if heard - at[s] <= RING_REACH:
                add(self.ask(s, int(rng.integers(2))), self.ans(s, val[s]))
        if rng.random() < 1 / 3:
            free = [s for s in range(len(SLOTS)) if s not in val]
            u = free[int(rng.integers(len(free)))]
            add(self.ask(u, int(rng.integers(2))), UNKNOWN)
        return turns

    def batch(self, seed, u, B=BATCH):
        rng = np.random.default_rng(seed * 104729 + u)
        rows = [self.encode_run(rng, self.fact_turns(rng)) for _ in range(B // 2)]
        rows += [self.turns.one(rng)[0] for _ in range(B - B // 2)]
        rows.sort(key=len)
        return rows


# ------------------------------------------------------------------------------------ networks
def load_arm(arm, seed, dev):
    rm.set_data("turns12")
    if arm == "H":
        net, vocab, saved = rm.load("H", seed, dev)
        lr0 = float(saved["config"]["lr"])
        mk = lambda B: rm.Stepper(net, B, dev, an.ANSWER_TEMP)  # noqa: E731
        return net, vocab, lr0, mk
    import l2_dt as l2  # noqa: E402
    net, vocab = l2.load_dt(seed, dev)
    mk = lambda B: l2.LayeredTimingStepper(net, B, dev, an.ANSWER_TEMP, S_rate=4)  # noqa: E731
    return net, vocab, L2DT_LR, mk


def ckpt(arm, seed):
    return rm.WORK / f"d3_facts_{arm}_s{seed}.pt"


# ------------------------------------------------------------------------------------ tests
def restart(st, mk, B):
    fresh = mk(B).st
    st.st = {k: (v if k in KEEP else fresh[k]) for k, v in st.st.items()}
    if hasattr(st, "pending_sil"):
        st.pending_sil = torch.zeros_like(st.pending_sil)


@torch.no_grad()
def converse(mk, vocab, dev, turns, gen, restart_after=None):
    """turns: list over turns of list over cases of questions. Each turn: the question, then the network's own
    answer. restart_after=t: after turn t's answer the state goes to rest except the notebook."""
    B = len(turns[0])
    st = mk(B)
    rm.feed_question(st, vocab, turns[0], dev, 0)
    said = [rm.say(st, vocab, dev, gen)]
    for t in range(1, len(turns)):
        if restart_after == t - 1:
            restart(st, mk, B)
            rm.feed_question(st, vocab, turns[t], dev, 0)
        else:
            rm.next_turn(st, vocab, turns[t], dev, 50)
        said.append(rm.say(st, vocab, dev, gen))
    return [[a for a, _ in s] for s in said]


def has(a, v):
    return an.mentions(a, [v.lower()])


def idk(a):
    s = a.lower()
    return "don't know" in s or "do not know" in s


@torch.no_grad()
def fact_tests(F, mk, vocab, dev, seed, tag):
    gen = torch.Generator(device=dev).manual_seed(77_000 + seed)
    rng = np.random.default_rng(55_000 + seed)
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    fill_q = [q["q"] for q in tests if q["set"] == "new pairing"]
    res = {}

    def pick_vals(which):
        cases = []
        for _ in range(N_CASES):
            s = int(rng.integers(len(SLOTS)))
            cases.append((s, F.value(rng, s, which)))
        return cases

    def fillers(n):
        return [[fill_q[int(rng.integers(len(fill_q)))] for _ in range(N_CASES)] for _ in range(n)]

    # FT1: told, d ordinary turns, asked (held-out values; made-up words)
    for which in ("held", "made"):
        for d in (0, 1, 2, 6, 12):
            if which == "made" and d > 2:
                continue
            cases = pick_vals(which)
            turns = [[F.tell(s, v) for s, v in cases]] + fillers(d) + [[F.ask(s) for s, _ in cases]]
            said = converse(mk, vocab, dev, turns, gen)
            res[f"FT1_{which}_d{d}"] = 100.0 * float(np.mean([has(a, v) for a, (_, v) in zip(said[-1], cases)]))
            res[f"FT1_{which}_d{d}_ack_names_value"] = 100.0 * float(np.mean([has(a, v) for a, (_, v) in
                                                                              zip(said[0], cases)]))
            if d == 1:
                res[f"FT1_{which}_examples"] = [dict(q=t0, said_first=s0, q_last=t1, said=s1) for t0, s0, t1, s1 in
                                                list(zip(turns[0], said[0], turns[-1], said[-1]))[:6]]
    # FT2: told, one ordinary turn, corrected, asked
    cases = pick_vals("held")
    news = [F.value(rng, s, "held", avoid=v) for s, v in cases]
    turns = [[F.tell(s, v) for s, v in cases]] + fillers(1) + [[F.correct(s, n) for (s, _), n in zip(cases, news)],
                                                               [F.ask(s) for s, _ in cases]]
    said = converse(mk, vocab, dev, turns, gen)
    res["FT2_newest"] = 100.0 * float(np.mean([has(a, n) for a, n in zip(said[-1], news)]))
    res["FT2_old"] = 100.0 * float(np.mean([has(a, v) for a, (_, v) in zip(said[-1], cases)]))
    res["FT2_examples"] = [dict(told=t0, corrected=t2, asked=t3, said=s3) for t0, t2, t3, s3 in
                           list(zip(turns[0], turns[2], turns[3], said[-1]))[:6]]
    # FT3: two slots told, the first corrected, the second asked
    a_cases, b_cases, c_vals = [], [], []
    for _ in range(N_CASES):
        s1, s2 = [int(x) for x in rng.choice(len(SLOTS), size=2, replace=False)]
        v1, v2 = F.value(rng, s1, "held"), F.value(rng, s2, "held")
        a_cases.append((s1, v1))
        b_cases.append((s2, v2))
        c_vals.append(F.value(rng, s1, "held", avoid=v1))
    turns = [[F.tell(s, v) for s, v in a_cases], [F.tell(s, v) for s, v in b_cases],
             [F.correct(s, c) for (s, _), c in zip(a_cases, c_vals)], [F.ask(s) for s, _ in b_cases]]
    said = converse(mk, vocab, dev, turns, gen)
    res["FT3_kept"] = 100.0 * float(np.mean([has(a, v) for a, (_, v) in zip(said[-1], b_cases)]))
    # FT4: one slot told, another asked
    told, asked = [], []
    for _ in range(N_CASES):
        s1, s2 = [int(x) for x in rng.choice(len(SLOTS), size=2, replace=False)]
        told.append((s1, F.value(rng, s1, "held")))
        asked.append(s2)
    turns = [[F.tell(s, v) for s, v in told]] + fillers(1) + [[F.ask(s) for s in asked]]
    said = converse(mk, vocab, dev, turns, gen)
    res["FT4_dont_know"] = 100.0 * float(np.mean([idk(a) for a in said[-1]]))
    stems = [SLOTS[s]["ans"].split("{v}")[0].strip().lower() for s in asked]
    res["FT4_invented"] = 100.0 * float(np.mean([(st_ in a.lower()) and not idk(a) for a, st_ in
                                                 zip(said[-1], stems)]))
    res["FT4_names_the_told_value"] = 100.0 * float(np.mean([has(a, v) for a, (_, v) in zip(said[-1], told)]))
    res["FT4_examples"] = [dict(told=t0, asked=t2, said=s2) for t0, t2, s2 in
                           list(zip(turns[0], turns[2], said[-1]))[:6]]
    # FT6: told, restart (state to rest, notebook kept), asked
    cases = pick_vals("held")
    turns = [[F.tell(s, v) for s, v in cases], [F.ask(s) for s, _ in cases]]
    said = converse(mk, vocab, dev, turns, gen, restart_after=0)
    res["FT6_after_restart"] = 100.0 * float(np.mean([has(a, v) for a, (_, v) in zip(said[-1], cases)]))
    said_nr = converse(mk, vocab, dev, turns, gen)
    res["FT6_same_without_restart"] = 100.0 * float(np.mean([has(a, v) for a, (_, v) in zip(said_nr[-1], cases)]))
    for k in list(res):
        if isinstance(res[k], float):
            res[k] = round(res[k], 2)
    print(f"[{tag}] " + json.dumps({k: v for k, v in res.items() if not k.endswith("examples")}), flush=True)
    return res


@torch.no_grad()
def old_skills(net, mk, vocab, dev, seed, tag):
    """FT5: held-out bits on the 12-turn text; naming the subject from rest (M2's measure on new pairings) and in a
    follow-up after a turn about it (T1's measure)."""
    gen = torch.Generator(device=dev).manual_seed(88_000 + seed)
    NL, _ = rm.vocab_ids(vocab)
    _, held = rm.records(vocab)
    bits = rm.held_bits(net, held, dev, NL)
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    T = [q for q in tests if q["set"] == "new pairing" and q.get("cat") in tn.FOLLOW]
    rest = rm.generate(mk, vocab, [q["q"] for q in T], dev, gen)
    st = mk(len(T))
    rm.feed_question(st, vocab, [q["other_pattern_q"] for q in T], dev, 0)
    rm.say(st, vocab, dev, gen)
    rm.next_turn(st, vocab, [tn.FOLLOW[q["cat"]][q["pattern"]] for q in T], dev, 50)
    fol = [a for a, _ in rm.say(st, vocab, dev, gen)]
    res = dict(held_out_bits=round(float(bits), 4),
               names_subject_from_rest=round(100.0 * float(np.mean([an.mentions(a, q["words"]) for a, q in
                                                                     zip(rest, T)])), 2),
               follow_up_names_subject=round(100.0 * float(np.mean([an.mentions(a, q["words"]) for a, q in
                                                                     zip(fol, T)])), 2),
               n=len(T))
    print(f"[{tag} old skills] {json.dumps(res)}", flush=True)
    return res


# ------------------------------------------------------------------------------------ training
def train(arm, seed, dev, updates=UPDATES):
    net, vocab, lr0, mk = load_arm(arm, seed, dev)
    F = Facts(vocab)
    NL, _ = rm.vocab_ids(vocab)
    out = dict(arm=arm, seed=seed, lr=lr0, updates=updates, batch=BATCH)
    print(f"{time.strftime('%H:%M:%S')} D3 {arm} s{seed}: {sum(p.numel() for p in net.parameters()):,} numbers, "
          f"lr {lr0}, {updates} updates of {BATCH} runs (half fact runs)", flush=True)
    net.eval()
    out["base_facts"] = fact_tests(F, mk, vocab, dev, seed, f"{arm} s{seed} base")
    out["base_old"] = old_skills(net, mk, vocab, dev, seed, f"{arm} s{seed} base")
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    steps = (2, 4)
    pick = np.random.default_rng(seed + 31).integers(0, 2, updates + 1)
    chunk = 128 if arm == "H" else 8
    t0, recent, log = time.perf_counter(), [], []
    net.train()
    for u in range(updates):
        x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch(F.batch(seed, u), None, NL, False))
        S = steps[int(pick[u])]
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        opt.zero_grad(set_to_none=True)
        msum, tot, ok = m.sum(), 0.0, True
        for i in range(0, x.shape[0], chunk):
            mc = m[i:i + chunk]
            nz = mc.sum(0).nonzero()
            if len(nz) == 0:
                continue
            Tc = int(nz.max()) + 1
            b = net.seq_loss(x[i:i + chunk, :Tc], y[i:i + chunk, :Tc], mc[:, :Tc], S, talk.CHAR_S / S)
            part = b * (mc.sum() / msum)
            if not torch.isfinite(part):
                ok = False
                break
            part.backward()
            tot += float(part.detach())
        if ok:
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            recent.append(tot)
        if (u + 1) % 50 == 0 or u + 1 == updates:
            b = float(np.mean(recent)) if recent else float("nan")
            recent = []
            log.append(dict(update=u + 1, train_bits=round(b, 4)))
            print(f"{time.strftime('%H:%M:%S')} D3 {arm} s{seed} update {u + 1:5d}/{updates}  train {b:.4f} bits/char  "
                  f"{(time.perf_counter() - t0) / (u + 1):.2f} s/update", flush=True)
    out["train_seconds"] = round(time.perf_counter() - t0, 1)
    out["log"] = log
    torch.save(dict(model=net.state_dict(), arm=arm, seed=seed), ckpt(arm, seed))
    net.eval()
    out["facts"] = fact_tests(F, mk, vocab, dev, seed, f"{arm} s{seed} after")
    out["old"] = old_skills(net, mk, vocab, dev, seed, f"{arm} s{seed} after")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{arm}_s{seed}.json").write_text(json.dumps(out, indent=1))
    print("exit=0", flush=True)
    return 0


# ------------------------------------------------------------------------------------ check, digest
def check(dev):
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    rm.set_data("turns12")
    vocab = rm.vocab_of_text()
    F = Facts(vocab)
    rng = np.random.default_rng(3)
    strings = []
    for s in range(len(SLOTS)):
        for f in range(2):
            for which in ("practice", "held", "made"):
                v = F.value(rng, s, which)
                strings += [F.tell(s, v, f), F.ack(s, v), F.correct(s, v, f, f), F.ask(s, f), F.ans(s, v)]
    strings.append(UNKNOWN)
    other = [t for t in strings if (np.asarray(vocab.encode(t)) == vocab.other).any()]
    say("1. every fact sentence is spelled in the networks' 73 symbols", not other, f"({len(strings)} sentences; "
        f"pool sizes " + ", ".join(f"{k} {len(v['practice'])}/{len(v['held'])}" for k, v in F.split.items()) +
        f", made-up {len(F.made)})")
    text_words = set(re.findall(r"[a-z']+", load_text(rm.TEXT).lower()))
    disjoint = all(not set(v["practice"]) & set(v["held"]) for v in F.split.values())
    say("2. held-out values are not practised, and the made-up words appear nowhere in the text",
        disjoint and len(F.made) == 100 and not (set(F.made) & text_words), f"(e.g. {', '.join(F.made[:5])})")
    runs = [F.fact_turns(np.random.default_rng(i)) for i in range(400)]
    asks_ok, n_ask, n_unk = True, 0, 0
    for turns in runs:
        heard, at = 1, {}
        for q, a in turns:
            heard += len(f"Q: {q}\nA: {a}\n\n")
            if a.startswith("Okay, "):
                at[a[len("Okay, "):]] = heard
            if a == UNKNOWN:
                n_unk += 1
            elif any(a == F.ans(s, v) for s in range(len(SLOTS)) for v in [a.split(" ")[-1][:-1]]):
                n_ask += 1
                key = lower_first(a)
                asks_ok = asks_ok and key in at and heard - len(f"Q: {q}\nA: {a}\n\n") - at[key] <= RING_REACH
    say("3. practice runs: every question's value was told (or corrected) within 220 heard characters before it",
        asks_ok and n_ask > 300, f"({n_ask} questions, {n_unk} untold questions in 400 runs; e.g. "
        f"{' | '.join(q + ' -> ' + a for q, a in runs[0])})")
    b = F.batch(1, 0)
    x, y, m = rm.make_batch(b, None, rm.vocab_ids(vocab)[0], False)
    say("4. a practice batch: 128 runs, half of them fact runs, sorted by length", len(b) == BATCH and
        all(len(b[i]) <= len(b[i + 1]) for i in range(len(b) - 1)), f"(x {x.shape}, {int(m.sum()):,} scored characters)")
    if dev == "cuda":
        for arm in ("H", "L2dt"):
            net, vocab2, lr0, mk = load_arm(arm, 1, dev)
            st = mk(4)
            rm.feed_question(st, vocab2, ["My dog's name is Rex."] * 4, dev, 0)
            before = {k: st.st[k].clone() for k in KEEP if k in st.st}
            fresh = mk(4).st
            restart(st, mk, 4)
            kept = len(before) >= 4 and all(torch.equal(st.st[k], v) for k, v in before.items())
            reset = all(torch.equal(st.st[k], fresh[k]) for k in st.st if k not in KEEP)
            notes = int(st.st["pos"][0]) if "pos" in st.st else -1
            say(f"5. {arm}: a restart keeps the notebook and puts the rest at rest", kept and reset and notes > 0,
                f"(notes kept: {notes}; lr {lr0})")
            net.train()
            xx, yy, mm = (torch.from_numpy(a[:8]).to(dev) for a in (x, y, m))
            loss = net.seq_loss(xx, yy, mm, 2, talk.CHAR_S / 2)
            loss.backward()
            net.eval()
            g = torch.Generator(device=dev).manual_seed(1)
            said = converse(mk, vocab2, dev, [["My dog's name is Rex."] * 8, ["What is my dog's name?"] * 8], g,
                            restart_after=None)
            say(f"6. {arm}: one practice loss is finite and a two-turn test conversation runs",
                math.isfinite(float(loss)), f"(loss {float(loss):.3f}; it said '{said[0][0]}' then '{said[1][0]}')")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def digest():
    rows = {}
    for f in sorted(OUT.glob("*_s*.json")):
        r = json.loads(f.read_text())
        rows[(r["arm"], r["seed"])] = r
    L = ["D3, TOLD FACTS, CORRECTIONS, 'I DON'T KNOW' AND A RESTART (d3_facts.py; pass_marks_d3_told_facts.txt). "
         "1,000 updates from the 12-turn networks, half fact runs; 512 held-out cases a test. base = before.",
         f"{'arm':5s} {'seed':>4s} | {'FT1 d0':>7s} {'d1':>6s} {'d2':>6s} {'d6':>6s} {'d12':>6s} | {'made d1':>7s} | "
         f"{'FT2 new':>7s} {'old':>5s} | {'FT3':>6s} | {'FT4 idk':>7s} | {'FT6':>6s} {'no rst':>6s} | {'bits':>6s} "
         f"{'rest%':>6s} {'T1%':>6s}"]

    def line(arm, seed, fx, od, tag):
        return (f"{arm:5s} {seed!s:>4s} | {fx['FT1_held_d0']:7.1f} {fx['FT1_held_d1']:6.1f} {fx['FT1_held_d2']:6.1f} "
                f"{fx['FT1_held_d6']:6.1f} {fx['FT1_held_d12']:6.1f} | {fx['FT1_made_d1']:7.1f} | "
                f"{fx['FT2_newest']:7.1f} {fx['FT2_old']:5.1f} | {fx['FT3_kept']:6.1f} | {fx['FT4_dont_know']:7.1f} | "
                f"{fx['FT6_after_restart']:6.1f} {fx['FT6_same_without_restart']:6.1f} | {od['held_out_bits']:6.3f} "
                f"{od['names_subject_from_rest']:6.1f} {od['follow_up_names_subject']:6.1f} {tag}")
    marks = {k: {} for k in ("FT1", "FT2", "FT3", "FT4", "FT5", "FT6")}
    for (arm, seed), r in sorted(rows.items()):
        L.append(line(arm, seed, r["base_facts"], r["base_old"], "(base)"))
        fx, od, bo = r["facts"], r["old"], r["base_old"]
        L.append(line(arm, seed, fx, od, ""))
        ft1 = [fx[f"FT1_held_d{d}"] for d in (0, 1, 2)]
        mk1 = [fx[f"FT1_made_d{d}"] for d in (0, 1, 2)]
        marks["FT1"].setdefault(arm, []).append(min(ft1) >= 85.0 and min(mk1) >= 60.0)
        marks["FT2"].setdefault(arm, []).append(fx["FT2_newest"] >= 90.0 and fx["FT2_old"] <= 5.0)
        marks["FT3"].setdefault(arm, []).append(fx["FT3_kept"] >= 90.0)
        marks["FT4"].setdefault(arm, []).append(fx["FT4_dont_know"] >= 80.0 and fx["FT4_invented"] <= 10.0)
        marks["FT5"].setdefault(arm, []).append(
            od["held_out_bits"] <= bo["held_out_bits"] + 0.05 and
            od["names_subject_from_rest"] >= bo["names_subject_from_rest"] - 3.0 and
            od["follow_up_names_subject"] >= bo["follow_up_names_subject"] - 3.0)
        ref = float(np.mean(ft1))
        marks["FT6"].setdefault(arm, []).append(fx["FT6_after_restart"] >= ref - 5.0)
    names = dict(FT1="FT1 (told 1-3 turns before: held-out values >= 85% and made-up words >= 60%, at d = 0, 1, 2)",
                 FT2="FT2 (corrected: the newest value >= 90%, the old <= 5%)",
                 FT3="FT3 (two told, one corrected: the other kept >= 90%)",
                 FT4="FT4 (never told: 'I don't know' >= 80%, invented <= 10%)",
                 FT5="FT5 (old skills: held-out bits within 0.05, naming from rest and in follow-ups within 3 points)",
                 FT6="FT6 (after a restart that keeps the notebook: within 5 points of FT1)")
    pred = dict(FT1=(70, 60), FT2=(45, 40), FT3=(60, 55), FT4=(35, 35), FT5=(70, 65), FT6=(55, 50))
    for k, nm in names.items():
        for i, arm in enumerate(("H", "L2dt")):
            got = marks[k].get(arm, [])
            res = "PASS" if got and all(got) else ("FAIL" if got else "not run")
            L.append(f"{nm} {arm}: {res} {got} (prediction {pred[k][i]}%)")
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text, flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "run", "digest"))
    ap.add_argument("--arm", default="H", choices=("H", "L2dt"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=UPDATES)
    o = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.cmd == "check":
        return check(dev)
    if o.cmd == "digest":
        return digest()
    return train(o.arm, o.seed, dev, o.updates)


if __name__ == "__main__":
    sys.exit(main())
