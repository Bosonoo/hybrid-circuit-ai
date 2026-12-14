"""Structural checks only. No optimizer step or test score."""
from pathlib import Path
import sys

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lessons import WORK, Codec, load_json
from pulse import count
from scenes import Reaches, scene, mask
from joint import make
from handpractice import objective, setup


def close(x, y):
    torch.testing.assert_close(x, y, atol=2.e-4, rtol=1.e-4)


def check():
    setup("cpu")
    d = load_json(WORK / "practice.json")
    c = Codec(d)
    ds = Reaches(d, c)
    table = torch.tensor(c.points())
    for seed in (1, 2, 3):
        full = ds.batch(seed, 131, False, "cpu", table)
        own = ds.batch(seed, 131, True, "cpu", table)
        for a, b in zip(full[:4], own[:4]):
            assert a[:32].equal(b)
        fake = scene(np.random.default_rng(seed), 64, True)
        x = ds.draw(seed, 131, False)[0]
        assert np.all(x.xy%2==1) and np.all(fake.xy%2==0)
        for col in range(3):
            frame = fake.raster(mask(np.full(64, col), np.ones(64)), "cpu")
            assert frame.shape == (64, 128*128, 3) and frame.max() <= 1
    sizes = []
    for arm in "CG":
        hand = make("hand", arm, 1, c, "cpu")
        net = make("joint", arm, 1, c, "cpu")
        sizes.append([count(hand), count(net), sum(t.numel() for t in net.parameters())])
        for obj, kind, data in [(hand, "hand", own), (net, "joint", full)]:
            objective(obj, kind, data).sum().backward()
            for k, t in obj.named_parameters():
                if t.requires_grad:
                    assert t.grad is not None and t.grad.isfinite().all(), k
        with torch.inference_mode():
            rgb, pos, _, _, q, gold = full
            use = 9
            rgb, pos, q, gold = (x[:use] for x in (rgb, pos, q, gold))
            q[..., 1] = -1
            a, v, loss = net(q, rgb, pos, gold)
            st = net.start(use)
            fixed = net.physical()
            for q0 in q.split(1, 1):
                turn, eye = net.prepare(q0, st, rgb, fixed, net.command.physical())
                st = turn.state
            for x, y in zip(eye, net.frame(st, rgb)):
                close(x, y)
            log = net.logprob(turn, gold, fixed)
            keep = gold[..., 0].ne(0)
            close(loss, -(log * keep).sum()/keep.sum())
            for i, p in enumerate(pos.unbind(1)):
                gate, delta, st = net.tick(st, p, eye)
                close(a[:, i], gate)
                close(v[:, i], delta)
            for b, e in zip(net.frame(st, None), net.frame(st, torch.zeros_like(rgb))):
                close(b, e)
            print(arm, "matched batch and streaming transitions")
    assert all(abs(c0/g0-1)<.01 for c0, g0 in zip(*sizes))
    print("Trainable hand and joint, total joint", sizes)


if __name__ == "__main__":
    check()
