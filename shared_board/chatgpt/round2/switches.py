"""SX. One recurrent population. Nothing outside it tracks the ball at prediction time."""
import argparse
import hashlib
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pulse import Charge, count
from lessons import HERE, WORK, load_json, save_json
from train import clock

H = dict(G=166, D=154, S=153)
BANDS = [(0, 32), (32, 64), (64, 128), (128, 256)]


def cases(b, t, rng):
    # Draw exactly in CS1 SHELL order. The environment applies swaps only
    # to compute supervision and test labels, never to transform the input.
    act = rng.random((b, t)) < .5
    event = np.where(act, rng.integers(3, size=(b, t)), rng.integers(2, size=(b, t)) + 3)
    swaps = np.array([[1, 0, 2], [0, 2, 1], [2, 1, 0], [0, 1, 2], [0, 1, 2]])
    state = np.zeros(b, dtype=np.int64)
    y = np.empty((b, t), np.int64)
    for i in range(t):
        state = swaps[event[:, i], state]
        y[:, i] = state
    return torch.from_numpy(np.eye(5, dtype=np.float32)[event]), torch.from_numpy(y), event


class Cell(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm, self.width = arm, H[arm]
        if arm == "G":
            self.gru = nn.GRU(5, self.width, batch_first=True)
        else:
            self.receive = nn.Linear(5, 32)
            self.charge = Charge(32, self.width, feedback=True, fast=True)
            if arm == "S":
                self.switch = nn.Linear(5, self.width)
                nn.init.normal_(self.switch.weight, std=1.)
                nn.init.constant_(self.switch.bias, .65)
        self.output = nn.Linear(self.width, 3)

    def forward(self, events, cut=False, mean=False):
        if self.arm == "G":
            x = events.reshape(-1, 1, 5) if cut else events
            return self.output(self.gru(x)[0]).reshape(*events.shape[:2], 3)
        currents = self.receive(events).tanh()
        if self.arm == "S":
            if mean:
                eye = torch.eye(5, device=events.device, dtype=events.dtype)
                route = self.switch(eye).sigmoid().mean(0)[None, None].expand(*events.shape[:2], -1)
            else:
                route = self.switch(events).sigmoid()
            routes = route.unbind(1)
        params = self.charge.physical()
        v = currents.new_zeros(currents.shape[0], self.width)
        signal = v
        history = []
        for t, x in enumerate(currents.unbind(1)):
            back = signal if self.arm == "D" else signal * routes[t]
            if cut:
                back = torch.zeros_like(back)
            # The cut leaves the passive capacitance intact.
            a, b = self.charge.affine(torch.cat((x, back), -1), params)
            v = a * v + b
            signal = (v * params[3]).tanh()
            history.append(signal)
        return self.output(torch.stack(history, 1))


def check():
    nets = {arm: Cell(arm) for arm in H}
    n = [count(m) for m in nets.values()]
    assert max(n)/min(n) < 1.01
    print("parameters", dict(zip(H, n)))
    # Independent answer key, tracking cup contents rather than the ball position.
    x, y, events = cases(64, 32, np.random.default_rng([1, 31, 3]))
    for row, expected in zip(events, y.tolist()):
        cups = [1, 0, 0]
        for e, target in zip(row, expected):
            if e < 3:
                i, j = [(0, 1), (1, 2), (0, 2)][e]
                cups[i], cups[j] = cups[j], cups[i]
            assert cups.index(1) == target
    for m in nets.values():
        z = m(x)
        assert z.shape == (64, 32, 3)
        assert torch.allclose(z[:, :16], m(x[:, :16]), atol=1e-5)
        F.cross_entropy(z.flatten(0, 1), y.flatten()).backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    print("answer key, causality and finite gradients passed")


@torch.inference_mode()
def trial(net, length, seed, **kwargs):
    xx, yy, _ = cases(200, length, np.random.default_rng([seed, 99, 3]))
    bands = BANDS if length == 256 else [(1024, 2048)]
    # Bound test memory on CPU.
    hits = torch.cat([net(x, **kwargs).argmax(-1) == y
                      for x, y in zip(xx.split(20), yy.split(20))])
    return dict(n=200, length=length, perfect=int(hits.all(1).sum()),
                counts=[int(hits[:, i:j].sum()) for i, j in bands],
                sizes=[200 * (j-i) for i, j in bands])


def run(name, device):
    arm, seed = name[0], int(name[1])
    torch.manual_seed(seed * 7 + 3)
    net = Cell(arm).to(device)
    start, now = clock(), time.perf_counter()
    opt = torch.optim.Adam(net.parameters(), lr=.001)
    rng = np.random.default_rng([seed, 31, 3])
    digest = hashlib.blake2b(digest_size=12)
    checkpoints = []
    for u in range(2000):
        x, y, raw = cases(64, 32, rng)
        digest.update(raw.tobytes())
        lr = (.001 if arm == "G" else .02) * (.1 + .45*(1 + math.cos(math.pi * u / 2000)))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        lp = net(x.to(device)).flatten(0, 1)
        loss = F.cross_entropy(lp, y.to(device).flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if (u+1) % 250 == 0:
            checkpoints.append([u+1, round(loss.item(), 6)])
            print(clock(), "SX", name, u+1, flush=True)
    net = net.cpu().eval()
    result = dict(started=start, run=name, parameters=count(net), state=net.width, updates=2000,
                  practice=digest.hexdigest(), training=checkpoints, seconds=round(time.perf_counter()-now, 3))
    result["standard"] = trial(net, 256, 7)
    result["long"] = trial(net, 2048, 171)
    result["cut"] = trial(net, 256, 7, cut=True)
    if arm == "S":
        result["mean"] = trial(net, 256, 7, mean=True)
    result["ended"] = clock()
    WORK.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), WORK / f"SX_{name}.pt")
    save_json(WORK / f"SX_{name}_result.json", result)


def final_pct(r):
    return r["counts"][-1] * 100 / r["sizes"][-1]


def report(export):
    folder = HERE / "results" / "SX"
    out = ["SX. Scores in percent. Perfect = entire 2048-event streams correct out of 200.",
           "run   size  nodes     1-32    33-64   65-128  129-256    cut    mean   1025-2048  perfect"]
    passes = {k: [] for k in ("V", "D", "S", "RG", "RD", "RS", "I")}
    for seed in "123":
        sizes, streams, acc = [], [], {}
        for a in "GDS":
            path = f"SX_{a}{seed}_result.json"
            r = load_json((WORK if export else folder) / path)
            assert r["run"] == a+seed and r["updates"] == 2000 and r["parameters"] == count(Cell(a))
            if export:
                save_json(folder / path, r)
            sizes.append(r["parameters"])
            streams.append(r["practice"])
            z = r["standard"]
            bands = [100 * i / n for i, n in zip(z["counts"], z["sizes"])]
            acc[a] = bands[-1]
            long = final_pct(r["long"])
            cut = final_pct(r["cut"])
            passes["R"+a].append(acc[a]-cut >= 40)
            if a == "G":
                passes["V"].append(acc[a] >= 90)
            else:
                passes[a].append(min(acc[a], long) >= 90)
            mean = "     --"
            if a == "S":
                muted = final_pct(r["mean"])
                mean = f"{muted:7.2f}"
                passes["I"].append(passes["S"][-1] and acc[a]-muted >= 20 and acc[a]-acc["D"] >= 10)
            out.append(f"{a}{seed} {r['parameters']:7d} {r['state']:5d} " + "".join(f"{x:9.3f}" for x in bands)
                       + f" {cut:7.2f} {mean} {long:11.3f} {r['long']['perfect']:6d}")
        assert max(sizes) / min(sizes) < 1.01 and len(set(streams)) == 1
    for key, marks in passes.items():
        prediction = ("RIGHT" if all(marks) == (key != "D") else "WRONG") if key != "RD" else "not predicted"
        out.append(f"{key}  " + "".join("+" if b else "-" for b in marks)
                   + f"   {'PASS' if all(marks) else 'FAIL'}   {prediction}")
    text = "\n".join(out) + "\n"
    if export:
        (folder / "digest.txt").write_text(text, encoding="utf-8", newline="\n")
    else:
        assert (folder / "digest.txt").read_text(encoding="utf-8") == text
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.runs == ["check"]:
        check()
    elif args.runs:
        for name in args.runs:
            run(name, args.device)
    else:
        report(args.export)
