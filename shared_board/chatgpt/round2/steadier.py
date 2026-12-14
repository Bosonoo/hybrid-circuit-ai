"""J1R. Same network and practice budget in updates. Remove motor timing shortcuts."""
import argparse
import hashlib
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import clock, setup, put
from lessons import WORK, Q, Codec, load_json, save_json, ans
from pulse import count
from joint import make
from scenes import Reaches, Scene, scene, COLOURS, SAY, NAMED, CORRECT, TELL

UPDATES = 2400
MORE = (
    "Will you touch the {v} spot?", "Can you move to {v}?", "Please touch {v}.",
    "Please move to the {v} target.", "I want you to reach {v}.", "Reach {v} for me.",
    "Could you please go to the {v} spot?", "Go over to {v}.", "Reach the {v} one.",
    "Please move the mouse to the {v} one.", "Can you move the mouse to {v} now?",
    "Would you move the mouse to the {v} spot?", "Take the mouse to {v} please.",
    "Go to the spot that is {v}.", "Please reach the target that is {v}.",
    "Can you touch the {v} one for me?", "Would you go to the {v} target?",
    "Move over to {v} for me.", "Could you take the mouse to the {v} target?",
    "Go to {v} now, please.", "Touch {v} for me.", "Will you move over to {v}?",
    "Go to the {v} one for me.", "Please go to the {v} target.",
)
CHANGE = (CORRECT, "Actually, my favourite colour is {v}.", "Sorry, my favourite colour is {v}.",
          "Wait, my favourite colour is {v}.")


class Steady(Reaches):
    def __init__(self, d, c):
        super().__init__(d, c)
        self.named = np.array([[c.ids(q.format(v=v)) for v in COLOURS] for q in NAMED*2+MORE], np.int32)
        self.corrections = np.array([[c.ids(q.format(v=v)) for v in COLOURS] for q in CHANGE], np.int32)

    def draw(self, seed, step, single_only):
        screen, view, hand, move, velocity, rows = super().draw(seed, step, False)
        rng = np.random.default_rng(993001 + 17339*seed + step)
        # No stereotyped place for "stop" in the sequence. A random
        # radial direction at each position, with an exact goal, near-goal
        # probes and starts. All arms see exactly the same first 32 cases.
        n = 112
        add = scene(rng, 16, False)
        screen = Scene(*(np.concatenate((x,y)) for x,y in zip(screen, add)))
        view = np.concatenate((view, np.ones((16,3), bool)))
        # Recover a practice-only teacher goal from the final exact hand sample.
        goal = np.concatenate((hand[:,-1], add.goals(rng.integers(3, size=16))))
        active = np.concatenate((move.any(1), np.zeros(16, bool)))
        angle = rng.uniform(-np.pi, np.pi, size=(n,20))
        base = np.array([90, 80, 64, 50, 36, 28, 18, 11, 8, 5, 4, 2.5, 2, 1.25, .80, .61, .515, .41, .20, 0])
        scale = base[None,:]*rng.uniform(.85,1.15, size=(n,20))
        direction = np.stack((np.cos(angle), np.sin(angle)), -1)
        pos = np.clip(goal[:,None] + scale[...,None]*direction, 0.,127.).astype(np.float32)
        pos[:,0] = screen.start
        pos = pos[np.arange(n)[:,None], rng.random((n,20)).argsort(1)]
        delta = goal[:,None] - pos
        dist = np.linalg.norm(delta, axis=-1)
        move = (active[:,None] & (dist>.50)).astype(np.float32)
        vel = delta*np.minimum(.25, 6./np.maximum(dist,.01))[...,None]*move[...,None]
        if single_only:
            return Scene(*(v[:32] for v in screen)), view[:32], pos[:32], move[:32], vel[:32], None
        # The final text has the ordinary reply as its only speech target.
        more = self.ordinary[rng.integers(len(self.ordinary),size=(16,4))].copy()
        correct = rng.integers(3, size=16)
        previous = (correct+rng.integers(1,3,size=16))%3
        more[:12,2,:Q] = self.first[previous[:12]]
        j = rng.integers(4,size=16)
        j[:6] = 0
        more[:,-1,:Q] = self.corrections[j,correct]
        more[12:,-1,:Q] = self.first[correct[12:]]
        more[:,-1,Q:] = self.say_tell[correct]
        return screen, view, pos, move, vel, np.concatenate((rows, more))


def objective(net, kind, data):
    frame, pos, move, vel, q, reply = data
    if kind=="hand":
        pred, speed, _ = net(frame, pos)
        word = pred.new_zeros(())
    else:
        pred, speed, word = net(q, frame, pos, reply)
    act = F.binary_cross_entropy_with_logits(pred, move)
    emphasis = 1. + 5. / (1. + vel.square().sum(-1))
    v = ((speed-vel).square().mean(-1) * emphasis).mean()/36.
    return torch.stack((act, v*16, .85*word))


def build(kind, name, c, device, initial):
    model = make(kind, name[0], int(name[1]), c, device, initial)
    if kind=="joint" and initial:
        with torch.no_grad():
            model.to_voice.bias[-1] = -4.
    return model


def load_revision(kind, name, c, device):
    weights = torch.load(WORK/f"J1R_{kind}_{name}.pt", map_location="cpu", weights_only=True)
    model = build(kind, name, c, device, False)
    model.load_state_dict(weights["model"], strict=True)
    return model.eval(), weights["meta"]


def train(kind, name, c, device, ds, table):
    stem = f"J1R_{kind}_{name}"
    if (WORK/(stem+".pt")).exists():
        print("Already finished", stem)
        return
    net = build(kind, name, c, device, True)
    rec = dict(name=name,kind=kind,started=clock(),updates=0,trainable=count(net),
               total=sum(p.numel() for p in net.parameters()), milestones=[], batch=32 if kind=="hand" else 112,
               state=net.width if kind=="hand" else sum(t.numel() for t in net.start(1)))
    print(clock(), stem, flush=True)
    slow, fast = [], []
    for k, p in net.named_parameters():
        if p.requires_grad:
            (fast if k.endswith((".pair",".logit_g",".rest")) else slow).append(p)
    groups = [dict(params=slow, scale=1.)]
    if fast:
        groups.append(dict(params=fast, scale=4.))
    opt = torch.optim.AdamW(groups, lr=.003, fused=device=="cuda", weight_decay=.01)
    com, h = [hashlib.blake2b(digest_size=12) for _ in range(2)]
    avg = torch.zeros(3,device=device)
    start = time.perf_counter()
    for j in range(UPDATES):
        batch = ds.batch(int(name[1]), j, kind=="hand", device, table, com, h)
        rate = .003 * min(1., (j + 1) / 80) * (.22 + .39 * (1 + math.cos(math.pi * j / UPDATES)))
        for g in opt.param_groups:
            g["lr"] = rate * g["scale"]
        opt.zero_grad(set_to_none=True)
        loss = objective(net, kind, batch)
        loss.sum().backward()
        torch.nn.utils.clip_grad_norm_(fast+slow,1.)
        opt.step()
        avg += loss.detach()
        if (j+1)%400==0:
            m = (avg/400).tolist()
            assert all(map(math.isfinite, m))
            avg.zero_()
            rec.update(updates=j+1, elapsed=round(time.perf_counter()-start, 2), ended=clock(),
                       common=com.hexdigest(), practice=h.hexdigest())
            rec["milestones"].append(dict(updates=j+1, losses=[round(v, 6) for v in m]))
            if j+1==UPDATES:
                put(net, stem, rec)
            save_json(WORK/(stem+"_train.json"),rec)
            print(clock(), stem, j+1,flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--kind",choices=["hand","joint","both"],default="both")
    args = ap.parse_args()
    setup(args.device)
    d = load_json(WORK/"practice.json")
    c = Codec(d)
    ds = Steady(d,c)
    table = torch.tensor(c.points(),device=args.device)
    for run in args.runs:
        for kind in (["hand","joint"] if args.kind=="both" else [args.kind]):
            train(kind,run,c,args.device,ds,table)


if __name__=="__main__":
    main()
