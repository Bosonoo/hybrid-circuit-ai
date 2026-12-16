"""Score two preregistered R3G panels, saving per-world outcomes as bits."""
import argparse
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gesture_world import World, order, fingerprint
from gesture_model import Gesture, ARMS
from gesture_train import OUT, HOME, PROTOCOL, checksum, hardware, save

PANELS = (835431, 145367)
N = 256


def bitstring(t):
    return "".join(map(str, t.int().cpu().flatten().tolist()))


def summarize(logits, goal, sched):
    """Keep pair order fixed. Metrics can be recomputed by world."""
    point, reverse, pen = [score[:, times].argmax(-1) for score, times in zip(logits, sched)]
    hit = point.eq(goal.point)
    spell = reverse.eq(goal.reverse)
    draw = pen.eq(goal.pen)
    twin = point[:, :2].eq(goal.point[:, :2].roll(len(point)//2, 0))
    bits = dict(hit=bitstring(hit), spell=bitstring(spell), draw=bitstring(draw),
                twin=bitstring(twin), stale=bitstring(point[:, 3].eq(goal.stale)))
    return bits


def unpack(bits):
    # Group all four initial questions of the two twins as one cluster.
    import numpy as np
    def restore(key, width):
        arr = np.frombuffer(bits[key].encode("ascii"), dtype=np.uint8)
        assert np.isin(arr, (48, 49)).all()
        return arr.reshape(2, -1, width) == 49
    hit = restore("hit", 5)
    reverse = restore("spell", 12).reshape(2, -1, 4, 3)
    pen = restore("draw", 24).reshape(2, -1, 4, 6)
    crossed = restore("twin", 2)
    stale = restore("stale", 1)
    spell = reverse.all(3)
    plan = pen.all(3)
    whole = hit.all(2) & spell.all(2) & plan.all(2)

    def avg(m):
        return np.moveaxis(m, 1, 0).reshape(hit.shape[1], -1).mean(-1)
    return dict(original=hit[0, :, :2].mean(1), counterfactual=hit[1, :, :2].mean(1),
                point=avg(hit[:, :, :2]), both=avg(hit[:, :, :2].all(2)),
                all_four=hit[:, :, :2].all((0, 2)), unknown=avg(hit[:, :, 2]),
                corrected=avg(hit[:, :, 3]), neighbor=avg(hit[:, :, 4]), stale=avg(stale),
                reverse=avg(spell), letter=avg(reverse), reverse_before=avg(spell[:, :, :2]),
                reverse_after=avg(spell[:, :, 2:]), pen=avg(plan), height=avg(pen),
                pen_before=avg(plan[:, :, :2]), pen_after=avg(plan[:, :, 2:]),
                whole=avg(whole), twin_complete=whole.all(0), exchanged=avg(crossed),
                exchange_both=avg(crossed.all(2)), exchange_all=crossed.all((0, 2)))


def pct(bits):
    return {k: round(100 * float(v.mean()), 6) for k, v in unpack(bits).items()}


def make(dev, panel, held, clutter, rate, intervention, b):
    return World(dev, panel, held, clutter, True, rate).batch(b, intervention)


def panel_result(model, dev, panel, b=N, create=make):
    bits, sig = {}, {}
    for tag, held, clutter, rate, intervention in [
            ("primary", True, 12, 10, "none"), ("slow", True, 12, 1, "none"),
            ("no_border", True, 12, 10, "no_border"), ("no_pixels", True, 12, 10, "no_pixels"),
            ("shuffle", True, 12, 10, "shuffle"), ("short", True, 2, 1, "none"),
            ("familiar", False, 2, 1, "none")]:
        streams, goal = create(dev, panel, held, clutter, rate, intervention, b)
        sched = order(clutter)
        sig[tag] = fingerprint((*streams, *goal))
        bits[tag] = summarize(model(streams)[0], goal, sched)
        if tag == "primary":
            for alt in ("cross", "clear"):
                moved = model(streams, at=2+clutter, intervention=alt)[0]
                bits[alt] = summarize(moved, goal, sched)
    return dict(panel=panel, pairs=b, data=sig, bits=bits,
                percent={k: pct(v) for k, v in bits.items()})


@torch.inference_mode()
def test(tag, dev, net=Gesture, protocol=PROTOCOL, panels=PANELS, create=make):
    arm, seed = tag[:-1], int(tag[-1])
    assert arm in ARMS and seed in (1, 2, 3)
    hardware(dev)
    model = net(arm).to(dev)
    weights = torch.load(HOME / protocol / (tag + ".pt"), weights_only=True, map_location=dev)
    model.load_state_dict(weights)
    trained = json.loads((OUT / protocol / f"{tag}_fit.json").read_text(encoding="utf-8"))
    assert checksum(model) == trained["model"]
    model.eval()
    records = [panel_result(model, dev, i, create=create) for i in panels]
    save(OUT / protocol / f"{tag}_test.json",
         dict(arm=arm, seed=seed, model=trained["model"], panels=records))
    print("scored", tag, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--runs", nargs="+")
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    opt = cli.parse_args()
    for job in opt.runs:
        test(job, opt.device)
