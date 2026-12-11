"""Eval-only irregular-time check on Layered L2 seed 1 (C1 of proposal_before_v1.md; 12 December 2026).
Imports layered.py and timing.py unchanged (zero edits to either file!).

Evaluates ~/Documents/data/answer/remember/layered_turns12_L2_s1.pt on:
  - normal stepping (S=4): pauses 0, 1, 5, 20, 60 s + slow typing (20-200 ms)
  - silence skipping (S=4, skip=True, <=12 doubling steps for 60 s): pauses 1, 5, 20, 60 s
  - step rates (S=1, 8, 16): pauses 0 and 1 s

Usage (from lane_bench/):
  python -I -B -u probes_10_11_dec/layered_timing_eval.py [--gpu-mem-gb 2.0]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import layered as ly  # noqa: E402
import remember as rm  # noqa: E402
import timing as tm  # noqa: E402

OUT = HERE / "results" / "timing"


class LayeredTimingStepper(tm.TimingStepper):
    """TimingStepper recognizing LayeredCircuitNet as a circuit (supports S_rate and skip_dts)."""

    def __init__(self, net, B, dev, temp=tm.an.ANSWER_TEMP, S_rate=4, skip=False):
        self.net, self.B, self.dev, self.temp = net, B, dev, temp
        self.S_rate, self.skip = S_rate, skip
        self.is_circuit = True
        self.is_hdt = False
        self.steps_taken = 0
        with torch.no_grad():
            self.P = net.physical()
            self.st = net.start(B)
        self.pending_sil = torch.zeros(B, dtype=torch.long, device=dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="L2", choices=("L", "L2"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gpu-mem-gb", type=float, default=2.0)
    o = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.gpu_mem_gb and dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, o.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))

    rm.set_data("turns12")
    vocab = rm.vocab_of_text()
    ck = ly.ckpt_path(o.arm, "turns12", o.seed)
    saved = torch.load(ck, map_location=dev, weights_only=False)
    net = ly.LayeredCircuitNet(o.arm, vocab.size, o.seed, dev, width=saved["W"])
    net.load_state_dict(saved["model"])
    net.eval()

    # Monkey-patch TimingStepper inside timing module for this process ONLY (timing.py file untouched!)
    tm.TimingStepper = LayeredTimingStepper
    t0 = time.perf_counter()
    res = dict(arm=o.arm, seed=o.seed, checkpoint=ck.name, results={})

    print(f"=== Layered {o.arm} s{o.seed}: normal stepping (S=4) ===", flush=True)
    res["results"][f"{o.arm}_s{o.seed}_normal"] = tm.eval_model_timing(
        f"{o.arm}_s{o.seed}_normal", net, vocab, dev, seed=o.seed, S_rate=4, skip=False,
        pauses=(0, 1, 5, 20, 60), do_slow=True)

    print(f"\n=== Layered {o.arm} s{o.seed}: silence skipping (S=4, skip=True) ===", flush=True)
    res["results"][f"{o.arm}_s{o.seed}_skip"] = tm.eval_model_timing(
        f"{o.arm}_s{o.seed}_skip", net, vocab, dev, seed=o.seed, S_rate=4, skip=True,
        pauses=(1, 5, 20, 60), do_slow=False)

    print(f"\n=== Layered {o.arm} s{o.seed}: step rates (S=1, 8, 16 at 0s & 1s) ===", flush=True)
    for r in (1, 8, 16):
        res["results"][f"{o.arm}_s{o.seed}_rate{r}"] = tm.eval_model_timing(
            f"{o.arm}_s{o.seed}_rate{r}", net, vocab, dev, seed=o.seed, S_rate=r, skip=False,
            pauses=(0, 1), do_slow=False)

    res["seconds"] = round(time.perf_counter() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"timing_layered_{o.arm}_s{o.seed}.json"
    out_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"saved {out_path.name} in {res['seconds']}s\nexit=0", flush=True)


if __name__ == "__main__":
    main()
