"""J1. Fixed matched practice. No scoring cases, auxiliary classifiers or target locations."""
import argparse
import hashlib
import math
from pathlib import Path
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import clock, setup, put
from lessons import WORK, load_json, save_json, Codec
from pulse import count
from joint import make, checkpoint
from scenes import Reaches

UPDATES = 2400


def objective(net, kind, batch):
    frame, pos, move, velocity, q, reply = batch
    if kind == "hand":
        pred, speed, _ = net(frame, pos)
        word = pred.new_zeros(())
    else:
        pred, speed, word = net(q, frame, pos, reply)
    act = F.binary_cross_entropy_with_logits(pred, move)
    # Velocity in units of 6 px. Include the zero velocities of quiet periods.
    v = (speed - velocity).square().mean() / 36
    return torch.stack((act, v * 16, .85 * word))


def fit(kind, name, c, dataset, table, device):
    arm, seed = name[0], int(name[1])
    path = checkpoint(kind, name)
    if path.exists():
        print("Already finished", path.stem)
        return
    net = make(kind, arm, seed, c, device).train()
    rec = dict(name=name, kind=kind, started=clock(), updates=0, trainable=count(net),
               total=sum(p.numel() for p in net.parameters()), milestones=[], batch=32 if kind=="hand" else 96,
               state=net.width if kind=="hand" else sum(t.numel() for t in net.start(1)))
    slow, fast = [], []
    for key, p in net.named_parameters():
        if p.requires_grad:
            (fast if key.endswith((".pair", ".logit_g", ".rest")) else slow).append(p)
    groups = [dict(params=slow, scale=1.)]
    if fast:
        groups.append(dict(params=fast, scale=4.))
    opt = torch.optim.AdamW(groups, lr=.003, fused=device=="cuda", weight_decay=.01)
    h, com = [hashlib.blake2b(digest_size=12) for _ in range(2)]
    avg = torch.zeros(3, device=device)
    start = time.perf_counter()
    print(clock(), path.stem, rec["trainable"], flush=True)
    for j in range(UPDATES):
        x = dataset.batch(seed, j, kind=="hand", device, table, com, h)
        rate = .003 * min(1., (j + 1) / 80) * (.22 + .39 * (1 + math.cos(math.pi * j / UPDATES)))
        for g in opt.param_groups:
            g["lr"] = g["scale"] * rate
        opt.zero_grad(set_to_none=True)
        loss = objective(net, kind, x)
        loss.sum().backward()
        torch.nn.utils.clip_grad_norm_(fast + slow, 1.)
        opt.step()
        avg += loss.detach()
        if (j+1) % 400 == 0:
            m = (avg / 400).tolist()
            assert all(map(math.isfinite, m))
            avg.zero_()
            rec.update(updates=j+1, elapsed=round(time.perf_counter()-start, 2), ended=clock(),
                       common=com.hexdigest(), practice=h.hexdigest())
            rec["milestones"].append(dict(updates=j+1, losses=[round(v, 6) for v in m]))
            if j + 1 == UPDATES:
                put(net, path.stem, rec)
            save_json(WORK / (path.stem + "_train.json"), rec)
            print(clock(), path.stem, j+1, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--kind", choices=("both", "hand", "joint"), default="both")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    setup(args.device)
    d = load_json(WORK / "practice.json")
    c = Codec(d)
    ds = Reaches(d, c)
    table = torch.tensor(c.points(), device=args.device)
    for name in args.names:
        assert name in [a+s for s in "123" for a in "CG"]
        for kind in (["hand", "joint"] if args.kind=="both" else [args.kind]):
            fit(kind, name, c, ds, table, args.device)


if __name__ == "__main__":
    main()
