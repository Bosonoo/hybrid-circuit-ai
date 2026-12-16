"""R3LR. The privileged pulse is used only to diagnose bad drive targets."""
import argparse
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from wave_stream import WaveRead, WaveLines
from wave_fit import load_wave, encode, drive_codes, PAD, standard, ROLES, envelope
from question_test import panel, measure, criteria, privileged, vocabulary
from word_eval import Scoped, check_pair, settings
from word_competition import load_competition
from long_visit import CFB, Player, save, visit, weights, prompt
from transfer import paired, signature

SALTS = (971047, 185233, 802173, 490727)


class Ideal:
    """Known question type, role and exact currents, for diagnosis only."""
    def __init__(self, selector, dev):
        self.dev = dev
        self.table = {tuple(encode([q], "cpu")[0].tolist()): i for q, i in privileged().items()}
        targets = torch.tensor([drive_codes(r) for r in ROLES], device=dev)
        self.wave = F.one_hot(targets, PAD+1).float()
        self.addr = selector(encode([standard(r) for r in ROLES], dev)).argmax(-1)

    def infer(self, lines):
        roles = torch.tensor([self.table.get(tuple(t), -1) for t in lines.tolist()], device=self.dev)
        indices = roles.clamp_min(0)
        return roles.ge(0), self.wave.index_select(0, indices), self.addr.index_select(0, indices)


def run(model, data, extra):
    a, b, c = data
    p = Player(model, len(a))
    return dict(five=visit(p, a, hook=WaveLines(a)), mixed=visit(p, b, hook=WaveLines(b)),
                two=paired(p, c, WaveLines(c)), extra=visit(p, extra, hook=WaveLines(extra)))


@torch.inference_mode()
def evaluate(seed, dev):
    check_pair(seed, "R3LR")
    src = weights(seed)
    tasks, meta = settings(SALTS[:3])
    extra = panel(SALTS[3])
    record = dict(seed=seed, meta=meta, extra_seed=SALTS[3], extra_signature=signature(extra), audit={})
    dst = f"results/R3LR/test_{seed}.json"
    record["A"] = measure(CFB(src, dev), tasks, extra, True)
    save(dst, record)
    for arm in "CG":
        selector = load_competition(seed, arm, dev)
        learner = load_wave(seed, arm, dev)
        ideal = Ideal(selector, dev)
        record["audit"][arm] = vocabulary(learner, ideal, (*tasks, extra), dev)
        for key, unit in (("X", None), ("L", learner), ("P", ideal)):
            if unit is None:
                result = measure(Scoped(src, dev, selector), tasks, extra)
            else:
                result = run(WaveRead(src, dev, selector, unit), tasks, extra)
            record[arm+key] = result
            result["grade"] = criteria(result, record["A"], record[arm+"X"])
            save(dst, record)
            print("saved", "R3LR", seed, arm, key, flush=True)


@torch.inference_mode()
def smoke(dev):
    torch.manual_seed(21508)
    for family in "CG":
        net = weights(1)
        selector = load_competition(1, family, dev)
        ideal = Ideal(selector, dev)
        p = Player(WaveRead(net, dev, selector, ideal), 1)
        q = Player(Scoped(net, dev, selector), 1)
        ix = torch.tensor([0], device=dev)
        p.state[6].uniform_(.1, .9)
        q.state[6].copy_(p.state[6])
        for line in ("Hi.", "My cat's name is Rex.", "What is my cat's name?",
                     "What is my teacher's name?", "I flip the switch.", "Draw my picture."):
            ids = encode([line], dev)
            p.net.message(p.state, ix, ids)
            q.net.message(q.state, ix, ids)
            for engine, seq in [(p, envelope(line)), (q, prompt(line))]:
                for mark in seq:
                    engine(torch.tensor([mark], device=dev))
            diff = max(float((x.float()-y.float()).abs().max()) for x,y in zip(p.state[:12], q.state, strict=True))
            assert diff < 1.e-5 and torch.equal(p.choice, q.choice), (family, diff)
            assert not any(v.any() for v in p.state[12:])
            p(torch.zeros_like(ix))
            q(torch.zeros_like(ix))
    print("six-part switches, inert padding, exact drives and live link parity OK")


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
