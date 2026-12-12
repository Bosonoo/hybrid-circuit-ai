"""Zero-Shot Hippocampal Neurogenesis Probe on M2 HopfieldEngram (13 December 2026).

Loads the trained 27,180-parameter M2HopfieldEngram x1 (K_eng=24) checkpoint and evaluates it
ZERO-SHOT (ZERO retraining, ZERO added parameters!) with K_eng = 24, 48, and 64 engram neurons
on never-seen held-out keys (N = 4..58) + B3 (60 s silence + 200 busy beats)!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

LANE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LANE))

import native_mem_m2 as m2  # noqa: E402

CK = Path.home() / "Documents" / "data" / "native_memory" / "m2_HopfieldEngram_x1_s1.pt"
OUT = LANE / "results" / "native_memory" / "m2" / "m2_HopfieldEngram_zeroshot_neurogenesis.json"


@torch.no_grad()
def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert CK.exists(), f"Missing {CK}"
    sd = torch.load(CK, map_location=dev, weights_only=False)["model"]
    task = m2.M2Task(dev)
    out = dict(checkpoint=CK.name, trainable_params=27180, zero_retraining=True, results={})
    print("=== Zero-Shot Hippocampal Neurogenesis Probe (M2HopfieldEngram x1 -> K_eng=24, 48, 64) ===", flush=True)
    for k_eng in (24, 48, 64):
        net = m2.M2HopfieldEngram(scale=1, seed=1, dev=dev).to(dev)
        net.load_state_dict(sd)
        net.K_eng = k_eng  # Grow engram neuron pool zero-shot — identical 27,180 weights!
        net.eval()
        curve = {}
        for nf in (4, 8, 16, 24, 32, 48, 58):
            curve[str(nf)] = m2.eval_m2_cond(
                net, task, nf, n_overwrite=min(4, nf // 2), busy_beats=40,
                held_keys=True, n_episodes=256, seed_off=100,
            )
        b3 = m2.eval_m2_cond(
            net, task, 16, n_overwrite=3, busy_beats=200, silent_beats=3000,
            held_keys=True, n_episodes=64, seed_off=500,
        )
        cap85 = max([int(k) for k, v in curve.items() if v["recall_pct"] >= 85.0], default=0)
        out["results"][f"K{k_eng}"] = dict(K_eng=k_eng, capacity_at_85pct=cap85, curve=curve, B3=b3)
        print(
            f"  K_eng={k_eng:2d}: cap85={cap85:2d} | "
            f"N4={curve['4']['recall_pct']:5.1f} N16={curve['16']['recall_pct']:5.1f} "
            f"N24={curve['24']['recall_pct']:5.1f} N32={curve['32']['recall_pct']:5.1f} "
            f"N48={curve['48']['recall_pct']:5.1f} N58={curve['58']['recall_pct']:5.1f} | "
            f"OW16={curve['16']['overwrite_new_pct']:5.1f}/{curve['16']['overwrite_old_pct']:4.1f} "
            f"AUC16={curve['16']['fam_auroc']:.4f} | B3={b3['recall_pct']:5.1f}%(fg {b3['fg_1back_pct']:5.1f}%)",
            flush=True,
        )
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
