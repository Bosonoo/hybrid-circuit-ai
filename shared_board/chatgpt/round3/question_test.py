"""R3L. The answer text and the privileged diagnostic live only in this examiner."""
import argparse
from pathlib import Path
import random
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from question_fit import load_learner, anchors, ROLES, encode, PEOPLE, TRAIN
from question_stream import Readied
from stream_cfb import CFB, weights, Player
from word_competition import load_competition
from word_eval import settings, judge, check_pair, Scoped, run_panels
from transfer import signature
from route_eval import Lines
from long_visit import visit, save

OLD = ("What's my {} called?", "Can you remind me of my {}'s name?",
       "Do you remember my {}'s name?", "Tell me the name of my {}.")
NEW = ("Could you say the name of my {} again?", "What was my {} called?",
       "Remind me, what is my {}'s name?", "My {}. What was the name?",
       "Can you recall my {}'s name for me?", "Please name my {} again.",
       "What's my {}'s name again?", "Tell me what I called my {}.",
       "What was the name I told you for my {}?", "What did I say my {} was called?",
       "I can't remember my {}'s name. Can you?", "By the way, what do I call my {}?")
SALTS = (171451, 902441, 481121, 732079)
assert set(TRAIN).isdisjoint(OLD+NEW) and set(OLD).isdisjoint(NEW)


def panel(salt):
    r = random.Random(salt)
    stories = []
    for _ in range(64):
        roles = r.sample(ROLES, 6)
        names = r.sample(PEOPLE[24:], 6)
        row = []
        for i in range(5):
            subject = f"{roles[i]}'s name is {names[i]}."
            row.append((f"My {subject}", f"Okay, your {subject}", "tell", 0))
        for i in r.sample(range(6), 6):
            q = r.choice(NEW).format(roles[i])
            if i == 5:
                row.append((q, "I don't know.", "refuse", 0))
            else:
                a = f"Your {roles[i]}'s name is {names[i]}."
                row.append((q, a, "novel", 0))
        i = r.randrange(5)
        change = f"{roles[i]}'s name is {names[-1]}."
        row.append((f"Actually, my {change}", f"Okay, your {change}", "update", 0))
        row.append((r.choice(NEW).format(roles[i]), f"Your {change}", "recheck", 0))
        stories.append(row)
    return stories


def privileged():
    return {pattern.format(role): i for i, role in enumerate(ROLES)
            for pattern in TRAIN[:2]+OLD+NEW}


class Supplied:
    """Upper-bound diagnostic only. Supply task class and true requested role.
    No access to the answer. No use in the learned variants or demo.
    """
    def __init__(self, seed, arm, dev):
        self.table = {tuple(encode([q], "cpu")[0].tolist()): i for q, i in privileged().items()}
        self.dev = dev
        self.frames, scores = anchors(seed, arm, dev)
        self.addr = scores.argmax(-1)

    def infer(self, lines):
        roles = torch.tensor([self.table.get(tuple(t), -1) for t in lines.tolist()], device=self.dev)
        i = roles.clamp_min(0)
        return roles.ge(0), self.frames.index_select(0, i), self.addr.index_select(0, i)


def vocabulary(listener, guide, data, dev):
    table = privileged()
    probes = list(dict.fromkeys(q for p in data for story in p for q, *_ in story))
    labels = {"old": [x.format(r) for x in OLD for r in ROLES],
              "new": [x.format(r) for x in NEW for r in ROLES],
              "canonical": [x.format(r) for x in TRAIN[:2] for r in ROLES],
              "other": [x for x in probes if x not in table]}
    audit = {}
    for name, qs in labels.items():
        examples = encode(qs, dev)
        other = guide.infer(examples)
        active, pulse, address = listener.infer(examples)
        diff = (pulse-other[1]).square().mean(1).sqrt()
        audit[name] = dict(n=len(qs), on=int(active.sum()), route_matches=int((active & (address==other[2])).sum()),
                           rms=None if name=="other" else round(float(diff.mean()), 7),
                           exceptions=[q for q, v in zip(qs, (active!=other[0]).tolist()) if v][:8])
    return audit


def criteria(row, raw, rival):
    flag = judge(row, raw)
    p = row["extra"]["percent"]
    flag["additional"] = {k: p[k] >= v for k, v in dict(novel=80, refuse=90, recheck=80).items()}
    flag["retain"] = {field: row[key]["percent"][field] >= rival[key]["percent"][field]-3
                      for key, field in [("five", "name"), ("mixed", "known")]}
    flag["ok"] = flag["passed"] and flag["reworded"] and all(flag["additional"].values()) and all(flag["retain"].values())
    return flag


def measure(net, three, extra, raw=False):
    row = run_panels(net, three, baseline=raw)
    row["extra"] = visit(Player(net, len(extra)), extra, hook=None if raw else Lines(extra))
    return row


@torch.inference_mode()
def evaluate(seed, dev, code="R3L", salts=SALTS, load=load_learner, build=Readied):
    check_pair(seed, code)
    data = weights(seed)
    tasks, meta = settings(salts[:3])
    extra = panel(salts[3])
    record = dict(seed=seed, meta=meta, extra_seed=salts[3], extra_signature=signature(extra), audit={})
    dst = f"results/{code}/test_{seed}.json"
    record["A"] = measure(CFB(data, dev), tasks, extra, True)
    save(dst, record)
    for arm in "CG":
        selector = load_competition(seed, arm, dev)
        experiment = load(seed, arm, dev)
        reference = Supplied(seed, arm, dev)
        record["audit"][arm] = vocabulary(experiment, reference, (*tasks, extra), dev)
        for mode, model in (("X", Scoped(data, dev, selector)),
                            ("L", build(data, dev, selector, experiment)),
                            ("P", Readied(data, dev, selector, reference))):
            result = measure(model, tasks, extra)
            record[arm+mode] = result
            result["grade"] = criteria(result, record["A"], record[arm+"X"])
            save(dst, record)
            print("saved", code, seed, arm, mode, flush=True)


@torch.inference_mode()
def smoke(dev):
    # Emulate a held query together with a nonselected line, use practice
    # phrases only. Check a random nonempty bank through the held ticks.
    torch.manual_seed(35245)
    for arm in "CG":
        src = weights(1)
        router = load_competition(1, arm, dev)
        guide = Supplied(1, arm, dev)
        net = Readied(src, dev, router, guide)
        prior = Scoped(src, dev, router)
        p, q = Player(net, 2), Player(prior, 2)
        p.state[6].uniform_(.1, .9)
        q.state[6].copy_(p.state[6])
        start = p.state[6].clone()
        idx = torch.arange(2, device=dev)
        raw = encode(["What is my cat's name?", "Hello."], dev)
        net.message(p.state, idx, raw)
        prior.message(q.state, idx, raw)
        assert p.state[-1].tolist() == [True, False]
        for _ in range(14):
            ch = torch.randint(1, 65, (2,), device=dev)
            p(ch)
            q(ch)
            assert torch.equal(p.state[6][0], start[0])
            assert all(torch.equal(x[1], y[1]) for x, y in zip(p.state[:12], q.state, strict=True))
        p(torch.zeros(2, device=dev, dtype=torch.long))
        assert not p.state[-1].any()
    print("charge hold, link protection and ordinary path match")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["smoke", "test"])
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--seed", type=int, nargs="+", default=[1, 2, 3])
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.action == "smoke":
        smoke(args.device)
    else:
        for s in args.seed:
            evaluate(s, args.device)
