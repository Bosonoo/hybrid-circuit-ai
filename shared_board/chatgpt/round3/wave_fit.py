"""R3LR. Distil ordinary input currents, preserving all live-state feedback."""
import argparse
import hashlib
from pathlib import Path
import random
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from question_fit import (Charge, Recurrent, encode, ROLES, HOME, ABC, standard, batch,
                          load_competition, STEPS, save)

PAD = 65
TIME = max(len("Q: " + standard(r)) for r in ROLES)
D = 24


def drive_codes(role):
    codes = [ABC[ch] for ch in "Q: " + standard(role)]
    return codes + [PAD] * (TIME-len(codes))


def envelope(q):
    """An idle position means no step, independent of a message's meaning."""
    letters = [ABC.get(ch, 64) for ch in "Q: "+q]
    return letters + [PAD]*max(0, TIME-len(letters)) + [ABC[c] for c in "\nA: "]


class Wave(nn.Module):
    """An analogue waveform, projected into the two original terminals.

    Only the simulator uses a one-hot channel target to fit the drive.
    No predicted text, forced answer characters or role table at runtime.
    """
    def __init__(self, family):
        super().__init__()
        width = dict(C=95, G=56)[family]
        cell = Charge if family == "C" else Recurrent
        self.embed = nn.Embedding(65, 24, padding_idx=0)
        self.unit = cell(72, width, fast=True)
        self.pool = nn.Linear(width, D+3)
        self.feature = nn.Linear(D, D)
        self.enable = nn.Sequential(nn.Linear(2*D, D), nn.Tanh(), nn.Linear(D, 1))
        self.current = nn.Linear(D, TIME * (PAD+1))
        self.route = nn.Linear(D, 7)

    def forward(self, text):
        x = self.embed(text).tanh()
        z = torch.zeros_like(x[:, :1])
        source = torch.cat([x, torch.cat([z, x[:, :-1]], 1), torch.cat([z, z, x[:, :-2]], 1)], -1)
        h, _ = self.unit(source)
        values = self.pool(h)
        a = values[:, :, D:].transpose(1, 2).masked_fill(text[:, None].eq(0), -1.e4).softmax(-1)
        pooled = a @ values[:, :, :D]
        latent = self.feature(pooled[:, 0]).tanh()
        switch = self.enable(pooled[:, 1:].flatten(1))[:, 0]
        return switch, self.current(latent).view(-1, TIME, PAD+1), self.route(latent)

    def infer(self, text):
        on, v, route = self(text)
        return on.ge(0), (3*v).softmax(-1), route.argmax(-1)


def fit(s, family, dev):
    target = torch.tensor([drive_codes(r) for r in ROLES], device=dev).repeat_interleave(8, 0)
    with torch.no_grad():
        selector = load_competition(s, family, dev)
        addr = selector(encode([standard(r) for r in ROLES], dev)).argmax(1).repeat_interleave(8)
    torch.manual_seed(348151 + s)
    net = Wave(family).to(dev)
    on = torch.cat([torch.ones(48, device=dev), torch.zeros(48, device=dev)])
    opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.0001)
    r = random.Random(7124509 + s)
    curve = []
    stamp = hashlib.blake2b(digest_size=16)
    start = int(time.time())
    for step in range(1, STEPS+1):
        lines = batch(r)
        stamp.update(("\n".join(lines)+"\n").encode())
        gate, volts, context = net(encode(lines, dev))
        ready = F.binary_cross_entropy_with_logits(gate, on)
        # Weight varying channels more than currents common to all requests.
        cost = F.cross_entropy(volts[:48].transpose(1, 2), target, reduction="none")
        scale = 1 + 3 * target.ne(target[0]).any(0).float()
        dist = (cost * scale).sum(1).mean() / scale.sum()
        local = F.cross_entropy(context[:48], addr)
        total = ready + 3*dist + .3*local
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        if step == 1 or step % 50 == 0:
            curve.append([step] + [float(y.detach()) for y in (total, ready, dist, local)])
    folder = HOME / "R3LR"
    folder.mkdir(exist_ok=True, parents=True)
    tag = family + str(s)
    torch.save(net.cpu().state_dict(), folder / f"{tag}.pt")
    save(f"results/R3LR/{tag}_fit.json", dict(family=family, seed=s, training=stamp.hexdigest(),
             parameters=sum(p.numel() for p in net.parameters()), updates=STEPS, curve=curve,
             started=start, ended=int(time.time()), pulses=TIME))
    print("saved", tag, flush=True)


def load_wave(s, family, dev):
    net = Wave(family)
    net.load_state_dict(torch.load(HOME / "R3LR" / f"{family}{s}.pt", weights_only=True, map_location="cpu"))
    return net.eval().to(dev)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--seed", type=int, nargs="+", default=[1, 2, 3])
    args = cli.parse_args()
    torch.set_num_threads(2)
    for seed in args.seed:
        for family in "CG":
            fit(seed, family, args.device)
