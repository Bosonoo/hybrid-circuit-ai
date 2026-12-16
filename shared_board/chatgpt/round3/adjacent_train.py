"""R3NR. No labels for timing, word and picture pairing, write or content."""
from collections import namedtuple
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gesture_world import Panels, fingerprint
from gesture_train import HOME, OUT, checksum, hardware, save, Updates
from gesture_story import create, words_for, HELD, HELD_CHANGE
from gesture_load import restore, digest, test
from adjacent import Adjacent, ARMS, SALTS, Drive

INTRO = ("meet {}.", "this is {}.", "this is my {}.", "the name is {}.",
         "this i call {}.", "here is {}.", "we call it {}.", "i name it {}.",
         "i say {}.", "we chose {}.", "a new pal {}.", "learn {}.", "call this {}.",
         "please call it {}.", "now meet {}.", "its label is {}.")
CHANGE = ("no, this is {}.", "actually this {}.", "i meant {}.",
          "now this is {}.", "oops i mean {}.", "instead use {}.", "i mean {}.")
BATCH, STEPS = 32, 600
Targets = namedtuple("Targets", "qt qr qd yt yr yd")
assert set(INTRO+CHANGE).isdisjoint(HELD+HELD_CHANGE)


def variants(r, task, word, kind):
    if task in ("teach", "change"):
        options = INTRO if task == "teach" else CHANGE
        return options[r.integers(len(options))].format(word)
    return words_for(r, task, word, kind)


def initialize(arm, seed, dev, paired):
    teacher = restore(arm+str(seed), dev)
    torch.manual_seed(595431+seed)
    net = Adjacent(arm, paired)
    report = net.load_state_dict(teacher.state_dict(), strict=False)
    assert all(x.split(".")[0] in ("field", "relevant") for x in report.missing_keys)
    assert not report.unexpected_keys
    return net.to(dev), checksum(teacher)


@torch.no_grad()
def practice(net, dev, seed, small=False):
    # Use just one history of each practice world, choosing its handedness
    # independently of the target. No held names or stroke codes.
    records = []
    stamp = hashlib.blake2b(digest_size=16)
    rng = torch.Generator(device=dev).manual_seed(563443 + seed)
    for j, mode in enumerate(("joint", "before", "after")):
        size = 16 if small else 128
        for group in range(1 if small else 4):
            salt = 648423 + seed*100 + j*10 + group
            x, at, goal, old, cut = create(dev, salt, 4, mode, size, False, 2, language=variants)
            ix = torch.arange(size, device=dev) + torch.randint(2, (size,), device=dev, generator=rng)*size
            signals = Panels(*(z.index_select(0, ix) for z in x))
            build = lambda z: torch.cat([z[k] for k in ("point", "unknown", "correct", "neighbor")], 1)
            out = Targets(*[t.index_select(0, ix) for t in
                            [build(at), at["reverse"], at["pen"], build(goal)[..., 0],
                             goal["reverse"], goal["pen"]]])
            stamp.update(fingerprint((*signals, *out)).encode())
            items = net.signals(signals)
            def pad(z):
                t = 27 - z.size(1)
                assert t >= 0
                return torch.cat((z, z.new_zeros(size, t, *z.shape[2:])), 1)
            records.append((Drive(*(pad(z) for z in items)), out))
    return tuple(type(row[0])(*(torch.cat(xs, 0) for xs in zip(*row))) for row in zip(*records)), stamp.hexdigest()


def loss(model, signals, targets):
    pred, _ = model.process(signals)
    batch = torch.arange(len(signals.key), device=signals.key.device)[:, None]
    cost = 0
    for logits, times, y in zip(pred, targets[:3], targets[3:]):
        z = logits[batch, times]
        cost = cost + F.cross_entropy(z.reshape(-1, z.size(-1)), y.flatten())
    return cost


class AdjacentFit(Updates):
    def __init__(self, net, item, device):
        self.model = net
        self.buffers = tuple(type(t)(*(z.clone() for z in t)) for t in item)
        self.optimizer = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=.004,
                                           weight_decay=.0001, fused=device == "cuda")
        self.graph = None
        if device == "cuda":
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.differentiate()
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.differentiate()

    def differentiate(self):
        self.optimizer.zero_grad(set_to_none=True)
        self.loss = loss(self.model, *self.buffers)
        self.loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.)


def take(data, ix):
    return tuple(type(t)(*(z.index_select(0, ix) for z in t)) for t in data)


def smoke(dev):
    counts = {}
    for family in "CG":
        for paired in (False, True):
            model, _ = initialize(family+"PE", 1, dev, paired)
            data, _ = practice(model, dev, 3, small=True)
            item = take(data, torch.arange(32, device=dev))
            start = checksum(model)
            opt = AdjacentFit(model, item, dev)
            assert torch.isfinite(opt.train(item)) and start != checksum(model)
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            with torch.no_grad():
                # Validate fixed receptor caching and arbitrary event segmentation.
                x = create(dev, 14512, 4, "after", 9, False, 2, language=variants)[0]
                z, st = model(x)
                extra = sum(y.numel() for y in st[1:]) // 18
                assert extra == 356 * paired
                state = None
                pieces = []
                for t in range(x.text.size(1)):
                    y, state = model(Panels(*(value[:, t:t+1] for value in x)), start=state)
                    pieces.append(y)
                err = max((v-torch.cat(parts, 1)).abs().max().item() for v, parts in zip(z, zip(*pieces)))
                assert err < (.16 if dev == "cuda" else .001)
                assert float(st.links.abs().max()) <= 1.00001
                counts[family+str(int(paired))] = dict(total=sum(p.numel() for p in model.parameters()),
                           fit=sum(p.numel() for p in model.parameters() if p.requires_grad),
                           extra=extra, online_error=err)
            del opt, data, model
    save(OUT / "R3NR" / f"smoke_{dev}.json", counts)
    print("checked", dev)


def fit(arm, seed, dev):
    ref, parent = initialize(arm, seed, dev, True)
    data, identity = practice(ref, dev, seed)
    draw = torch.Generator(device=dev).manual_seed(1859029+seed)
    idx = torch.randint(1536, (STEPS, BATCH), device=dev, generator=draw)
    assert len(data[0].text) == 1536
    for match in ("O", "T"):
        tag = arm + str(seed)
        model, base = initialize(arm, seed, dev, match=="T")
        assert base == parent
        code = "R3NR"+match
        info = dict(arm=arm, seed=seed, timing=match, practice=identity, index=fingerprint([idx]),
                    start=checksum(model), parent=base, curve=[], updates=STEPS, batch=BATCH,
                    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    total=sum(p.numel() for p in model.parameters()), started=int(time.time()))
        opt = AdjacentFit(model, take(data, idx[0]), dev)
        for i, ix in enumerate(idx.unbind(0), 1):
            val = opt.train(take(data, ix))
            if i == 1 or i % 100 == 0:
                info["curve"].append([i, float(val)])
        for name, p in model.named_parameters():
            if not p.requires_grad:
                assert torch.equal(ref.state_dict()[name], p)
        info.update(model=checksum(model), ended=int(time.time()))
        (HOME / code).mkdir(exist_ok=True, parents=True)
        torch.save(model.state_dict(), HOME / code / f"{tag}.pt")
        save(OUT / code / f"{tag}_fit.json", info)
        print("saved", code, tag, info["ended"]-info["started"], flush=True)
        del opt, model


def reread(tag, dev, mode="T"):
    return restore(tag, dev, lambda arm: Adjacent(arm, mode=="T"), "R3NR"+mode)


def evaluate(dev):
    for mode in ("F", "O", "T"):
        code = "R3NR"+mode
        fn = restore if mode == "F" else lambda t, d: reread(t, d, mode)
        test(dev, 32, code, fn, SALTS, ARMS)
        digest(code, SALTS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["smoke", "fit", "test"])
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    cli.add_argument("--runs", nargs="*", default=[k+s for s in "123" for k in ARMS])
    opt = cli.parse_args()
    hardware(opt.device)
    if opt.action == "smoke":
        smoke(opt.device)
    elif opt.action == "fit":
        for tag in opt.runs:
            assert tag[:-1] in ARMS and tag[-1] in "123"
            fit(tag[:-1], int(tag[-1]), opt.device)
    else:
        evaluate(opt.device)
