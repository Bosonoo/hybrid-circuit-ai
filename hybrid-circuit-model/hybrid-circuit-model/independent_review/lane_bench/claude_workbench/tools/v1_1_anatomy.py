#!/usr/bin/env python3
"""V1.1's anatomy: where its trained numbers are, how big its state is, and how fast its cells move.

Written by Claude (an AI assistant made by Anthropic) on 16 December 2026, from v1_anatomy.py, for v1.1's page on
Hugging Face. It trains nothing and changes nothing. It opens one finished network of set run3 (arm CFB: the cascade
with links that remember, a loop and a reset line) and

  1. counts its trained numbers part by part, the way the scripts count them (a link that a mask leaves out is
     not a number), and checks that the parts add up to net.trained();
  2. counts the numbers of its state (lane voltages, cell voltages, link voltages, the last key activity, the bank's
     last outputs, which the loop reads);
  3. types one made-up session of 2,048 characters to it from rest (desk_world4.py, reader 11) and records, for
     every small step of every cell, the retention factor  a = exp(-(total conductance) * dt / C)  that the exact
     scan uses. From a it gives each layer's effective time constant  tau = -dt / ln(a);
  4. gives the quartiles of each layer's trained capacitances.

usage, from anywhere:
  python -I -B v1_1_anatomy.py --nets FOLDER [--seed 1] [--out FILE.json]

FOLDER holds v1_run3_CFB_s<seed>.pt (the network files are not in the repository: see hf_v1_1/README.md). The three
result files that the scripts read to open a network are in results/circuit_v1/run3/.

"typed.seconds" depends on the machine. Every other figure is fixed by the network, the text and the seed of the
sample below, and came out as in ../counts/v1_1_anatomy_s1.json on 16 December 2026 (seed 1, two processor cores).
"""
import argparse
import json
import sys
import time
from pathlib import Path

LB = Path(__file__).resolve().parents[2]          # .../independent_review/lane_bench
if str(LB) not in sys.path:
    sys.path.insert(0, str(LB))

import numpy as np
import torch

import circuit_lang3 as c3
import circuit_lang6 as c6
import circuit_lang7 as c7
import circuit_v1 as v1
import circuit_v1_long as vl
import layered as ly

LAYERS = ("layer 1", "layer 2", "layer 3", "layer 4", "output cells")


def anatomy(nets, seed=1, characters=2048, reader=11):
    c3.NETS = Path(nets)
    out = {}
    vl.use_world(vl.world_of("run3"))             # the set's picture world: 4 (desk_world4.py's text, 65 symbols)
    dw = vl.dw
    arm = vl.load("run3", "CFB", seed)
    net = arm.net
    net.eval()
    V, W = net.V, net.W
    out["symbols"], out["cells_a_layer"], out["trained_numbers"] = V, W, int(net.trained())

    # 1. the trained numbers, part by part
    parts = {}
    parts["input lanes (gain, output scale, each lane's leak and capacitance)"] = 2 + 2 * V
    for name, lay in zip(LAYERS, net.layers()):
        parts[name + ": links to the two rails"] = 2 * int(lay.mask.sum().item())
        parts[name + ": bias, leak and capacitance of each cell"] = 3 * lay.width
    parts["gates of the lanes and of the four layers' cells"] = 2 * V + 4 * W * 4
    parts["gates that read the bank's 96 outputs"] = 4 * c6.N_C
    own = {n: p.numel() for n, p in net.links.named_parameters()}
    loop = sum(v for n, v in own.items() if n.startswith("l_"))
    reset = sum(v for n, v in own.items() if n.startswith("r_"))
    parts["the bank's own numbers (drives of key lines, value lines, write strength)"] = sum(own.values()) - loop - reset
    parts["the loop (48 cells that read the bank's last outputs and drive its lines)"] = loop
    parts["the reset line (one pull a head)"] = reset
    out["parts"], out["bank_own"], out["sum_parts"] = parts, own, sum(parts.values())

    # 2. the state
    st = net.start(1)
    out["state"] = {k: int(v.numel()) for k, v in st.items()}
    out["state_total"] = sum(out["state"].values())
    out["links"] = dict(heads=c6.HEADS, key_lines=c6.D_KEY, value_lines=c6.D_VAL + 1, shared_sums=c6.D_F,
                        outputs=c6.N_C, loop_cells=c7.D_L)
    out["sources_read_by_each_layer"] = {name: int(lay.mask.shape[1]) for name, lay in zip(LAYERS, net.layers())}
    out["time"] = dict(substeps_a_beat=c3.S, dt_s=c3.DT, beat_s=c3.S * c3.DT)

    # 3. how fast the cells move: every small step's retention factor, taken where the exact scan receives it
    rec = []
    keep = ly.parallel_scan

    def spy(a, b, v0, *k, **kw):
        rec.append(a.detach())
        return keep(a, b, v0, *k, **kw)

    ly.parallel_scan = spy
    try:
        r = dw.reader(reader, characters, dw.PRACTICE_TURNS)
        ids = r[0] if isinstance(r, tuple) else r
        x = torch.as_tensor(np.asarray(ids)[:characters].astype(np.int64)).view(1, -1)
        t0 = time.time()
        with torch.no_grad():
            logits, _ = net(x, net.start(1))
        out["typed"] = dict(characters=int(x.shape[1]), seconds=round(time.time() - t0, 1))
        pred = logits.argmax(-1)[0, :-1]
        out["typed"]["next_character_first_choice_right_pct"] = round(
            float((pred == x[0, 1:]).float().mean()) * 100, 2)
    finally:
        ly.parallel_scan = keep
    names = ["input lanes"] + list(LAYERS)
    assert len(rec) == len(names), (len(rec), [tuple(a.shape) for a in rec])
    taus = {}
    g = torch.Generator().manual_seed(0)
    for nm, a in zip(names, rec):
        a = a.double().clamp(1e-300, 1 - 1e-12)
        tau = (-c3.DT / torch.log(a)).flatten()
        samp = tau[torch.randperm(tau.numel(), generator=g)[:2_000_000]]
        q = torch.quantile(samp, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], dtype=torch.double))
        taus[nm] = dict(shape=list(a.shape), tau_s_p5_p25_p50_p75_p95=[float(f"{v:.4g}") for v in q],
                        share_slower_than_100ms=round(float((tau > 0.1).double().mean()) * 100, 2),
                        share_slower_than_1s=round(float((tau > 1.0).double().mean()) * 100, 2),
                        share_slower_than_10s=round(float((tau > 10.0).double().mean()) * 100, 2))
    out["time_constants"] = taus

    # 4. the trained capacitances
    caps = {}
    for nm, lay in zip(LAYERS, net.layers()):
        C = lay.physical(torch.float32)[3].double()
        caps[nm] = [float(f"{v:.4g}") for v in
                    torch.quantile(C, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.double))]
    out["capacitance_min_q1_median_q3_max"] = caps
    v1.unpoint()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", required=True, help="the folder that holds v1_run3_CFB_s<seed>.pt")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None, help="where to write the figures as JSON (default: print only)")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = anatomy(a.nets, a.seed)
    text = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(text)
    print(text)
    ok = out["sum_parts"] == out["trained_numbers"]
    print("the parts add up to the trained numbers" if ok else "THE PARTS DO NOT ADD UP", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
