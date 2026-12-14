"""L1 locked two-stage recipe. Data and weights stay outside the repository."""
import argparse
import hashlib
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lessons import WORK, Codec, Practice, load_json, save_json, Q
from pulse import build, count


def clock():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def setup(device):
    torch.set_num_threads(2)
    if device == "cuda":
        mem = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., 4.8 * 2**30 / mem))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def put(net, stem, report):
    path = WORK / f"{stem}.pt"
    temp = path.with_suffix(".new")
    torch.save(dict(meta=report.copy(), model=net.state_dict()), temp)
    temp.replace(path)


def train(arm, seed, device, d, codec, data, table):
    name = f"L1_{arm}{seed}"
    record = WORK / f"{name}_train.json"
    if record.exists() and load_json(record)["updates"] == 4800:
        print("Already finished", name, flush=True)
        return
    net = build(arm, codec, seed, device)
    report = dict(started=clock(), arm=arm, seed=seed, parameters=count(net), widths=net.widths,
                  state_per_session=sum(v[0].numel() for v in net.start(1)), updates=0, batch=48,
                  turns=6, milestones=[])
    print(name, report["started"], flush=True)
    start = time.perf_counter()
    hasher = hashlib.blake2b(digest_size=12)
    rng = np.random.default_rng(seed * 6611)
    for phase, suffix in enumerate(("talk", "mixed")):
        physical, rest = [], []
        for key, p in net.named_parameters():
            (physical if key.endswith((".pair", ".logit_g", ".rest")) else rest).append(p)
        groups = [dict(params=rest, multiplier=1.)]
        if physical:
            groups.append(dict(params=physical, multiplier=5.))
        opt = torch.optim.AdamW(groups, lr=.0025, weight_decay=.01, fused=(device == "cuda"))
        avg = torch.zeros((), device=device)
        for j in range(2400):
            u = 2400 * phase + j
            r = data.batch(seed, u)
            noise = rng.random(r[:, :, :Q].shape, dtype=np.float32) < .075
            hasher.update(r.tobytes())
            hasher.update(noise.tobytes())
            x = table[torch.from_numpy(r).to(device, non_blocking=True).long()]
            # Word dropout on the learned identity only. Raw spelling is unaltered.
            question = x[:, :, :Q, 0]
            question.masked_fill_(torch.from_numpy(noise).to(device, non_blocking=True) & question.ne(0), 1)
            rate = (.003 if phase == 0 else .0022) * min(1., (j + 1) / 80)
            rate *= .2 + .4 * (1 + math.cos(math.pi * j / 2400))
            for g in opt.param_groups:
                g["lr"] = g["multiplier"] * rate
            opt.zero_grad(set_to_none=True)
            loss = net(x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            avg += loss.detach()
            if (j + 1) % 200 == 0:
                mean = avg.item() / 200
                if not math.isfinite(mean):
                    raise FloatingPointError("Nonfinite objective")
                avg.zero_()
                report["updates"] = u + 1
                elapsed = round(time.perf_counter() - start, 3)
                report["milestones"].append(dict(update=u+1, seconds=elapsed, practice_nll=round(mean, 6)))
                report["practice_checksum"] = hasher.hexdigest()
                report["elapsed"] = elapsed
                report["as_of"] = clock()
                if j == 2399:
                    put(net, name + "_" + suffix, report)
                save_json(record, report)
                print(clock(), name, "updates", u + 1, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="C1 G1 C2 G2 C3 G3")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    setup(args.device)
    d = load_json(WORK / "practice.json")
    c = Codec(d)
    data = Practice(d, c)
    table = torch.tensor(c.points(), device=args.device)
    for run in args.runs:
        a, s = run
        assert a in "CG" and s in "123"
        train(a, int(s), args.device, d, c, data, table)


if __name__ == "__main__":
    main()
