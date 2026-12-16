"""R3N. Scoring and paired contrasts for arbitrary-order gesture stories."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gesture_train import HOME, OUT, Gesture, ARMS, hardware, checksum, save, fingerprint
from gesture_story import SALTS, CONDITIONS, PANEL, create, chunk
from gesture_digest import bootstrap, ci


def restore(tag, dev, net=Gesture, protocol="R3G"):
    model = net(tag[:-1]).to(dev)
    path = HOME / protocol / (tag + ".pt")
    trained = json.loads((OUT / protocol / f"{tag}_fit.json").read_text(encoding="utf-8"))
    model.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
    assert checksum(model) == trained["model"]
    return model.eval()


def part(model, sample):
    inputs, at, goal, old, cut = sample
    idx = torch.arange(len(old), device=old.device)[:, None]
    pred, _ = model(inputs)
    row = {}
    for key, target in goal.items():
        out = getattr(pred, key if key in ("pen", "reverse") else "point")
        value = out[idx, at[key]].argmax(-1).reshape_as(target)
        row[key] = (value == target).all(2)
        if key == "correct":
            row["stale"] = value[:, :, 0].eq(old[:, None])
    for alt in ("cross", "clear"):
        scores = model(inputs, at=cut, intervention=alt)[0].point
        match = scores[idx, at["point"]].argmax(-1)
        goal_p = goal["point"][..., 0]
        if alt == "cross":
            row["swapped"] = match[:, :2].eq(goal_p[:, :2].roll(len(old)//2, 0))
            row["unaffected"] = match[:, 2:].eq(goal_p[:, 2:])
        else:
            row["erased"] = match.eq(goal_p)
    return row


def joined(parts):
    bits = {}
    for key in parts[0]:
        out = torch.cat([p[key].view(2, len(p[key])//2, -1) for p in parts], 1)
        if out.numel():
            bits[key] = "".join(str(v) for v in out.int().cpu().flatten().tolist())
    return bits


def unpack(bits):
    def restore(v):
        vec = np.frombuffer(v.encode("ascii"), np.uint8)
        assert np.isin(vec, (48, 49)).all()
        return vec.reshape(2, PANEL, -1) == 49
    raw = {k: restore(v) for k, v in bits.items()}
    mean = lambda vec: vec.mean((0, 2))
    rates = {k: mean(v) for k, v in raw.items()}
    initial = raw["point"]
    allok = np.logical_and.reduce([raw[k].all(2) for k in
                                   ("point", "pen", "reverse", "unknown", "correct", "neighbor")])
    rates.update(first=initial[0].mean(1), second=initial[1].mean(1),
                 twins=initial[:, :, :2].all((0, 2)), complete=allok.mean(0), both=allok.all(0),
                 loss=mean(initial) - rates["erased"])
    return rates


def checks(table):
    return {k: table[k] >= floor for k, floor in
            dict(first=80, second=80, reverse=80, pen=70, unknown=90, correct=80,
                 neighbor=80, swapped=80, loss=30).items()}


@torch.inference_mode()
def test(dev, width, protocol="R3N", restore_fn=restore, salts=SALTS, arms=ARMS):
    hardware(dev)
    models = {a+s: restore_fn(a+s, dev) for s in "123" for a in arms}
    assert PANEL % width == 0
    for salt in salts:
        for kind, n in CONDITIONS:
            sample = create(dev, salt, n, kind)
            inputs, at, target, old, cut = sample
            identity = fingerprint((*inputs, *at.values(), *target.values(), old))
            parts = {tag: [] for tag in models}
            for offset in range(0, PANEL, width):
                case = chunk(sample, offset, width)
                for name, model in models.items():
                    parts[name].append(part(model, case))
            data = dict(seed=salt, condition=kind, cases=PANEL, width=width, meanings=n,
                        events=len(inputs.text[0]), start=cut, signature=identity,
                        rows={k: joined(v) for k, v in parts.items()})
            save(OUT / protocol / f"{kind}_{salt}.json", data)
            del sample, inputs, parts
            print("saved", protocol, kind, salt, flush=True)


def digest(protocol="R3N", salts=SALTS):
    out = OUT / protocol
    rows, support = [], {}
    contrasts = {}
    fields = ["point", "first", "second", "swapped", "erased", "reverse", "pen", "unknown",
              "correct", "neighbor", "stale", "twins", "complete", "both"]
    for seed in salts:
        w = bootstrap(PANEL, seed + 3637)
        numbers = {}
        for kind, n in CONDITIONS:
            d = json.loads((out / f"{kind}_{seed}.json").read_text(encoding="utf-8"))
            assert d["seed"] == seed and d["meanings"] == n and d["condition"] == kind
            for tag, packed in sorted(d["rows"].items()):
                a = unpack(packed)
                numbers[tag, kind] = a
                metrics = {k: 100 * np.mean(v) for k, v in a.items()}
                good = checks(metrics)
                row = [str(seed), kind, tag, str(int(all(good.values())))]
                rows.append(",".join(row+[f"{metrics[k]:.4f}" for k in fields]))
                support[f"{seed}_{kind}_{tag}"] = {k: ci(v, w) for k, v in a.items()}
        for f in "CG":
            for control in ("FE", "PS"):
                for s in "123":
                    left, right = f+"PE"+s, f+control+s
                    if (left, "six") not in numbers or (right, "six") not in numbers:
                        continue
                    result = {k: ci(numbers[left, k]["point"]-numbers[right, k]["point"], w)
                              for k in ("two", "six", "twelve")}
                    result["passed"] = result["six"][0] >= 10 and result["two"][0] >= -2
                    contrasts[f"{seed}_{left}_{right}"] = result
    table = ["panel,case,model,pass," + ",".join(fields)] + rows
    (out / "per_panel.csv").write_text("\n".join(table)+"\n", encoding="utf-8", newline="\n")
    save(out / "paired.json", dict(intervals=support, contrasts=contrasts))
    print("rows", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["test", "digest"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--width", default=32, type=int)
    opt = parser.parse_args()
    if opt.action == "test":
        test(opt.device, opt.width)
    digest()
