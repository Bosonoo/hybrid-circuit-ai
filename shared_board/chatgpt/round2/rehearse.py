"""The one L1R revision. Second-phase practice only. No changes to Pulse or decoding."""
import argparse
import hashlib
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lessons import (WORK, Q, A, W, Codec, Practice, ans, correct, forms, load_json, save_json, words)
from pulse import build, count
from train import clock, setup, put

# Common words that might otherwise be mistaken for ordinary conversation.
COMMON = ("river window forest light music star cloud dream rainbow ocean sky flower sun moon beach garden "
          "morning night street summer winter spring tree house hat song book pocket door water grass lake "
          "stone hill road game pencil bird train desk bowl glass chair farm garden snow rain wind watch "
          "camera chair tiger horse bee apple branch sand fish plate sail key air clock shoe bear school "
          "house paper shop doctor part park friend hand place tooth rock ball lamp wall room sea").split()
OPEN = ["", "", "Oh, ", "Please, ", "Well, ", "Hello, ", "Now, ", "By the way, ",
        "Hey, ", "So, ", "One more thing. ", "I was wondering, ", "Just a moment. "]
END = ["", "", "", " please", " for me", " today", " this time", " right now", " if you can",
       " one more time", " as well", " at the moment", " as I said"]
INSERT = ("really now you think so still please just also today again well usually very first often "
          "once much kindly um yesterday say have said named happen maybe name remember might "
          "wonder perhaps were mean some then pick tell choice ever did was find that right "
          "anything this wanted would only always with the those what about we me our your is").split()


def expansions(d, s):
    base_t, base_a = forms(d, s)
    if s < 5:
        n = ["dog", "cat", "sister", "best friend", "teacher"][s]
        thing = "my " + n
        t = [f"Meet {{v}}, my {n}.", f"Everyone calls my {n} {{v}}.", f"You can call my {n} {{v}}.",
             f"For my {n} the name is {{v}}.", f"My {n}'s new name is {{v}}.",
             f"I picked {{v}} for my {n}.", f"I named my {n} {{v}} yesterday.",
             f"{{v}} happens to be my {n}.", f"My {n} is {{v}}.", f"I have a {n} whose name is {{v}}."]
        a = [f"Do you know the name of my {n}?", f"Can you name my {n}?",
             f"Which name belongs to my {n}?", f"What about my {n}'s name?",
             f"Who is my {n} again?", f"What name did I pick for my {n}?",
             f"Please remind me about my {n}.", f"Who was my {n}?",
             f"My {n}, what is their name?", f"What name did my {n} have?"]
    elif s < 7:
        n = ["colour", "food"][s-5]
        thing = "my " + n
        t = [f"I choose {{v}} as my {n}.", f"When it comes to {n} I like {{v}}.",
             f"{{v}} is my top {n}.", f"I prefer {{v}} for {n}.", f"The best {n} for me is {{v}}.",
             f"{{v}} happens to be my favourite {n}.", f"I really like {{v}} most for {n}.",
             f"My {n} of choice is {{v}}.", f"I prefer the {n} {{v}}.", f"My best {n} is {{v}}."]
        a = [f"What {n} do I prefer?", f"Do you know my top {n}?", f"Tell me my choice of {n}.",
             f"What sort of {n} do I love?", f"Name my favourite {n}.", f"Which {n} do I prefer most?",
             f"How about my favourite {n}?", f"What did I choose for {n}?", f"What {n} was my choice?",
             f"Is there a {n} I like best?"]
    else:
        thing = "my home"
        t = ["I stay in {v}.", "I have a place in {v}.", "I am at home in {v}.",
             "My home is {v}.", "The town is {v}.", "I usually live in {v}.", "I moved to {v}.",
             "I am living over in {v}.", "{v} is the place I live.", "I live near the centre of {v}."]
        a = ["Where is it I live?", "Name my town.", "In which place do I live?",
             "Could you remind me of my home?", "What do I call home?", "Which town am I from?",
             "Do you remember the place I live in?", "Where was my home?", "Where did I say I live?",
             "Which place is my home?"]
    a += [f"How about {thing}?", f"What about {thing} again?", f"And {thing}?",
          f"I need you to remind me about {thing}.", f"Tell me about {thing}."]
    return base_t, base_a, t, a


def surface(d, s, part, rng):
    t, a, mix_t, mix_a = expansions(d, s)
    ask = part == 2
    default = a if ask else t
    chosen = rng.choice(default if rng.random() < .52 else mix_a if ask else mix_t)
    if part == 1:
        chosen = correct(chosen, rng.randrange(1, 6))
    base = chosen
    if rng.random() < .65:
        chosen = rng.choice(OPEN) + chosen[:-1] + rng.choice(END) + chosen[-1]
        if len(words(chosen.format(v="X"))) > Q:
            chosen = base
    # Additional generic noise in the user's phrasing. Never drop a word
    # here. No auxiliary token targets and no training on the exam.
    if rng.random() < .40:
        pieces = chosen.split()
        for _ in range(rng.randint(1, 3)):
            pieces.insert(rng.randrange(len(pieces)), rng.choice(INSERT))
        variant = " ".join(pieces)
        if len(words(variant.format(v="X"))) <= Q:
            chosen = variant
    return chosen


class Longer(Practice):
    def __init__(self, d, c):
        super().__init__(d, c)
        rng = random.Random(41593)
        common = sorted({w for w in COMMON if w in c.inp})
        self.common = np.array([[c.add_word(w.capitalize() if s in (0, 1, 2, 3, 4, 7) else w)
                                 for w in common] for s in range(8)], dtype=np.int32)
        self.forms = []
        self.q = np.empty((8, 3, 2048, Q), np.int32)
        for s in range(8):
            for j in range(3):
                for i in range(2048):
                    text = surface(d, s, j, rng)
                    self.forms.append(text)
                    row = c.ids(text, template=True)
                    assert row.count(-1) == int(j != 2)
                    self.q[s, j, i] = row

    def batch(self, seed, update):
        rng = np.random.default_rng(451412 + seed * 100000 + update)
        talk = self.ordinary(rng, 24).reshape(6, 24, Q+A)
        mix = self.normal[rng.integers(len(self.normal), size=(6, 24))].copy()
        r = random.Random(351407 + seed*100000 + update)
        # Instructions, corrections and requests are turned into text here.
        # Every training row contains just ordinary vocabulary and raw letters.
        for i in range(6):
            n = r.choice(((1, 2, 3), (2, 3, 4, 5), (4, 5, 6), (5, 6, 7, 8),
                          (5, 6, 7, 8), (6, 7, 8))[i])
            topics = r.sample(range(8), 8)
            told, free = topics[:n], topics[n:]
            edits = r.sample(told, r.randrange(0, min(4, n)+1))
            first = [(s, 0) for s in told]
            changes = [(s, 1) for s in edits]
            if r.random() < .5:
                for s, j in changes:
                    first.insert(r.randint(first.index((s, 0))+1, len(first)), (s, j))
                changes = []
            audit = told + free[:r.randint(1, 3)] + r.choices(told, k=r.randint(0, 2))
            r.shuffle(audit)
            if r.random() < .55:
                first.insert(r.randint(1, len(first)), (first[0][0], 2))
            schedule = first + changes + [(s, 2) for s in audit]
            # When the row is full, only late questions can be truncated.
            schedule = schedule[:24]
            pos = sorted(r.sample(range(24), len(schedule)))
            if r.random() < .5:
                gap = 24 - len(schedule)
                p = len(first+changes)
                pos = list(range(p)) + list(range(p+gap, 24))
            remembered = {}
            for t, (s, j) in zip(pos, schedule):
                if j != 2:
                    roll = r.random()
                    pool = (self.fresh[s] if roll < .65 else self.common[s] if roll < .85
                            else self.v[s, :self.nv[s]])
                    value = r.choice(pool)
                    while value in remembered.values():
                        value = r.choice(self.fresh[s])
                    remembered[s] = value
                question = self.q[s, j, r.randrange(self.q.shape[2])]
                code = 0 if j < 2 else 1 if s in remembered else 2
                mix[i, t, :Q], mix[i, t, Q:] = question, self.reply[s, code]
                line = mix[i, t]
                line[line == -1] = remembered.get(s, 0)
        return np.concatenate((talk, mix))


def check(d, c, data):
    # All blind checks are local. Only practice and the talk snapshots are needed for training.
    from reserve import held
    from prepare import d3
    frozen = {x.lower() for s in range(8) for g in (0, 1)
              for part in held(s, g) for x in part}
    assert not frozen.intersection(x.lower() for x in data.forms)
    panel = load_json(WORK / "panels.json")
    assert not set(panel["made"]) & {w.lower() for w in c.pool}
    used = {c.pool[int(i)].lower() for i in data.common.flatten()}
    assert not used & {w.lower() for pool in d3.POOLS.values() for w in pool}, used & {
        w.lower() for pool in d3.POOLS.values() for w in pool}
    baseq = {q["q"].lower() for q in panel["test"]}
    assert not baseq & {x.lower() for x in data.forms}
    for s in (1, 2, 3):
        for u in (0, 1, 777, 2399):
            b = data.batch(s, u)
            assert b.shape == (12, 24, Q+A)
            assert (b >= 0).all() and (b[:, :, Q:] == 1).sum() == 288
            assert np.array_equal(b, data.batch(s, u))
    print("24-turn shape, repeated draws, negative index, end wire and held-out checks passed")
    print(len(used), "common types", len(set(data.forms)), "distinct forms before substitution")


def repeat(run, device, c, data, table):
    shared = WORK / f"L1_{run}_talk.pt"
    obj = torch.load(shared, map_location="cpu", weights_only=True)
    arm, seed = run[0], int(run[1])
    assert obj["meta"]["updates"] == 2400
    net = build(arm, c, seed, device)
    net.load_state_dict(obj["model"])
    report = dict(started=clock(), arm=arm, seed=seed, parameters=count(net), widths=net.widths,
                  state_per_session=sum(v[0].numel() for v in net.start(1)), updates=2400, batch=12,
                  turns=24, milestones=list(obj["meta"]["milestones"]), resume=2400)
    name = f"L1R_{run}"
    print(clock(), name, "resumed", flush=True)
    start = time.perf_counter()
    h = hashlib.blake2b(digest_size=12)
    h.update(obj["meta"]["practice_checksum"].encode("ascii"))
    params = {}
    for key, p in net.named_parameters():
        mult = 5. if key.endswith((".pair", ".logit_g", ".rest")) else 1.
        if key.startswith(("wires.", "speak.", "emit.", "choice.")):
            mult *= .32
        params.setdefault(mult, []).append(p)
    opt = torch.optim.AdamW([dict(params=v, multiplier=m) for m, v in params.items()],
                            lr=.0022, weight_decay=.01, fused=device=="cuda")
    avg = torch.zeros((), device=device)
    rng = np.random.default_rng(seed * 6611)
    for j in range(2400):
        r = data.batch(seed, j)
        noise = rng.random(r[:, :, :Q].shape, dtype=np.float32)
        noise = noise < np.array([.075] * 6 + [.025] * 6, dtype=np.float32)[:, None, None]
        h.update(r.tobytes())
        h.update(noise.tobytes())
        x = table[torch.from_numpy(r).to(device, non_blocking=True).long()]
        question = x[:, :, :Q, 0]
        question.masked_fill_(torch.from_numpy(noise).to(device, non_blocking=True) & question.ne(0), 1)
        rate = .0022 * min(1., (j+1) / 80) * (.2 + .4 * (1+math.cos(math.pi*j/2400)))
        for g in opt.param_groups:
            g["lr"] = g["multiplier"] * rate
        opt.zero_grad(set_to_none=True)
        loss = net(x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        avg += loss.detach()
        if (j+1) % 200 == 0:
            mean = avg.item() / 200
            assert math.isfinite(mean)
            avg.zero_()
            elapsed = round(time.perf_counter()-start, 3)
            report["updates"] = j + 2401
            report["milestones"].append(dict(update=j+2401, seconds=elapsed, practice_nll=round(mean, 6)))
            report["practice_checksum"] = h.hexdigest()
            report["elapsed"] = elapsed
            report["as_of"] = clock()
            if j == 2399:
                put(net, name + "_mixed", report)
            save_json(WORK / f"{name}_train.json", report)
            print(clock(), name, "updates", j+2401, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    setup(args.device)
    d = load_json(WORK/"practice.json")
    c = Codec(d)
    data = Longer(d, c)
    if args.runs == ["check"]:
        check(d, c, data)
        return
    table = torch.tensor(c.points(), device=args.device)
    for run in args.runs:
        repeat(run, args.device, c, data, table)


if __name__ == "__main__":
    main()
