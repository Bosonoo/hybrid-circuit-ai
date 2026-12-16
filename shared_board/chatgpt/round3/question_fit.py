"""R3L. Distil question-only voltages from an empty circuit. No facts in the targets."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from route_train import Charge, Recurrent, encode, ROLES, HOME, PEOPLE, variant
from stream_cfb import DEPTHS, CFB, ABC, weights
from word_competition import load_competition
from word_credit import unrelated
from long_visit import save

LENS = (*DEPTHS[:6], *DEPTHS[7:])
DIM = sum(LENS)
D = 24
FAMILY_WIDTH = dict(C=95, G=56)
STEPS = 900
TRAIN = (
    "What is my {}'s name?", "What is my {} called?", "Which name does my {} have?",
    "How do I call my {}?", "I'd like my {}'s name.", "What did I name my {}?",
    "Have you got a name for my {}?", "Recall what I call my {}.",
    "Say my {}'s name.", "Can I hear my {}'s name?", "Remind me what my {} is called.",
    "What's the name I gave my {}?", "Who is my {}?", "Name my {} for me.",
    "Give me my {}'s name.", "Do you know what my {} is called?",
    "Did you learn my {}'s name?", "Please tell me my {}'s name.",
    "My {}'s name again?", "Please recall the name of my {}.",
    "Can you give me the name for my {}?", "Remember what I named my {}?",
    "What name belongs to my {}?", "I forgot my {}'s name.",
    "Could you name my {}?", "The name of my {}, please.",
    "Do you recall the name I use for my {}?", "Who did I say my {} is?",
    "Please say what my {} is called.", "I need the name of my {}.",
    "How about my {}'s name?", "I want to know the name of my {}.",
    "You remember what I named my {}, right?", "What name did we give the {}?",
)


def distractor(r):
    if r.random() < .55:
        return unrelated(r)
    role, name = r.choice(ROLES), r.choice(PEOPLE[:24])
    clause = r.choice([f"my {role}'s name is {name}.", f"my {role} is called {name}."])
    return r.choice([variant(clause, r), variant(clause, r), variant(clause, r),
                     f"I have a {role}.", f"{name}.", f"Where is my {role}?",
                     f"My {role} likes milk.", f"How old is my {role}?", f"I like my {role}.",
                     f"My {role} is in the garden.", "What is my name?", "Are you my friend?"])


def batch(r):
    rows = [r.choice(TRAIN).format(role) for role in ROLES for _ in range(8)]
    return rows + [distractor(r) for _ in range(48)]


def standard(role):
    return f"What is my {role}'s name?"


@torch.no_grad()
def anchors(seed, family, dev):
    base = CFB(weights(seed), dev)
    router = load_competition(seed, family, dev)
    # Use the last punctuation of an ordinary question from rest. No response
    # prefix, no writes from a fact, no example answers in the guide target.
    lines = [standard(r) for r in ROLES]
    frames = []
    single = [torch.tensor([i], device=dev) for i in range(65)]
    for line in lines:
        state = base.initial(1)
        for char in "Q: "+line:
            _, state, _ = base.step(single[ABC[char]], state)
        frames.append(torch.cat((*state[:6], *state[7:]), 1))
    return torch.cat(frames), router(encode(lines, dev))


class Listener(nn.Module):
    """Two independent pooling currents within a single charging layer.

    The predicted state contains no mutable link values. A fresh character
    view is pooled for each incoming utterance. No text retained afterwards.
    """
    def __init__(self, family):
        super().__init__()
        width = FAMILY_WIDTH[family]
        unit = Charge if family == "C" else Recurrent
        self.embed = nn.Embedding(65, 24, padding_idx=0)
        self.unit = unit(72, width, fast=True)
        self.head = nn.Linear(width, D+3)
        self.frame = nn.Linear(D, DIM)
        self.route = nn.Linear(D, 7)
        self.register_buffer("centre", torch.zeros(DIM))
        self.register_buffer("span", torch.ones(DIM))

    def forward(self, text):
        x = self.embed(text).tanh()
        z = torch.zeros_like(x[:, :1])
        source = torch.cat([x, torch.cat([z, x[:, :-1]], 1), torch.cat([z, z, x[:, :-2]], 1)], -1)
        h, _ = self.unit(source)
        gains = self.head(h)
        attention = gains[:, :, -2:].transpose(1, 2).masked_fill(text[:, None].eq(0), -1e4)
        summary = attention.softmax(-1) @ gains[:, :, :-2]
        latent = summary[:, 0, :D].tanh()
        return summary[:, 1, D], self.frame(latent), self.route(latent)

    def infer(self, text):
        gate, frame, addr = self(text)
        return gate >= 0, self.centre + self.span * frame, addr.argmax(-1)


def fit(s, family, dev):
    torch.manual_seed(527314 + s)
    target, desired = anchors(s, family, dev)
    # Same starting randomness for both arms' data. Network parameters
    # follow the arm-specific implementation.
    torch.manual_seed(715031 + s)
    net = Listener(family).to(dev)
    net.centre.copy_(target.mean(0))
    net.span.copy_(target.std(0, unbiased=False).clamp_min(.001))
    u = ((target - net.centre) / net.span).repeat_interleave(8, 0)
    addr = desired.argmax(1).repeat_interleave(8)
    on = torch.cat([torch.ones(48, device=dev), torch.zeros(48, device=dev)])
    opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.0001)
    r = random.Random(7124509+s)
    curve = []
    stamp = hashlib.blake2b(digest_size=16)
    start = int(time.time())
    for step in range(1, STEPS+1):
        lines = batch(r)
        stamp.update(("\n".join(lines)+"\n").encode())
        gate, predicted, context = net(encode(lines, dev))
        ready = F.binary_cross_entropy_with_logits(gate, on)
        dist = F.mse_loss(predicted[:48], u)
        local = F.cross_entropy(context[:48], addr)
        total = ready + 3 * dist + .3 * local
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        if step == 1 or step % 50 == 0:
            curve.append([step] + [float(y.detach()) for y in (total, ready, dist, local)])
    folder = HOME / "R3L"
    folder.mkdir(exist_ok=True, parents=True)
    tag = family + str(s)
    torch.save(net.cpu().state_dict(), folder / f"{tag}.pt")
    save(f"results/R3L/{tag}_fit.json", dict(family=family, seed=s, training=stamp.hexdigest(),
             parameters=sum(p.numel() for p in net.parameters()), updates=STEPS, curve=curve,
             started=start, ended=int(time.time()), width=FAMILY_WIDTH[family]))
    print("saved", tag, flush=True)


def load_learner(s, family, dev):
    net = Listener(family)
    net.load_state_dict(torch.load(HOME / "R3L" / f"{family}{s}.pt", weights_only=True, map_location="cpu"))
    return net.eval().to(dev)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--seed", type=int, nargs="+", default=[1, 2, 3])
    opt = cli.parse_args()
    torch.set_num_threads(2)
    for seed in opt.seed:
        for family in "CG":
            fit(seed, family, opt.device)
