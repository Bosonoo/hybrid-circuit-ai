"""R3H. Change one internal coupling. Reuse the six sealed round-two packages."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
R2 = HERE.parent / "round2"
sys.path.insert(0, str(R2))
# The old readers use this variable at import time. No writes to their directory.
os.environ["CIRCUIT_WORK"] = os.environ.get("ROUND_TWO", str(Path.home() / "Documents/data/chatgpt-v1/round2"))
from candidate_model import Circuit, MouseStream, NAMES
from candidate_extra import from_package
from contact_model import DRIVES
from after_speech import prepare, Spoken, setup, referee
from sequence import B, Carry
from lessons import WORK, load_json
from interrupt_world import TIMING, KINDS, N, build
from interrupt_test import session
from contact_mark import unpack, chunks, count

PANELS = [(693017, 731585), (300137, 128519)]


class Release(Circuit):
    mode = "A"

    @property
    def field(self):
        return self.hand.width + DRIVES

    def event(self, state, hand, eye, motor_weights=None, visual=None):
        base = state.motion
        j = self.field
        level = base[:, j]
        if self.mode == "H":
            # Use the existing command ownership test in the pen current too.
            # In particular, no change in stored control voltage or other state.
            vals = base.clone()
            vals[:, j] = level * level.ge(0.5)
            state = state._replace(motion=vals)
        on, vel, pen, st = super().event(state, hand, eye, motor_weights, visual)
        if self.mode in ("H", "F"):
            after = st.motion.clone()
            after[:, j] = level * (0.5**(1/8) if self.mode == "F" else 1.)
            st = st._replace(motion=after)
        return on, vel, pen, st


def load_agent(name, device):
    d = load_json(WORK / "practice.json")
    c = Spoken(d)
    network, meta = from_package("J2R")(name, c, device, "J2R")
    assert type(network) is Circuit
    network.__class__ = Release
    return MouseStream(network, c), c, d


def bits(x):
    return "".join("1" if v else "0" for v in x)


def assess(row, when):
    """B1i semantics. Include movement while blank and every early contact."""
    first = unpack(row["first"]["events"])
    invalid = first["any_press"] | ((when == "waiting") & first["any_move"])
    result = dict(prefix=int(invalid.sum()))
    for tag in KINDS:
        e = unpack(row[tag]["events"])
        if tag in "SW":
            good = ~(e["any_move"] | e["any_press"])
        else:
            click, point = chunks(e)
            good = np.r_[count(click, True)[1], count(point, False)[1]]
        good &= ~invalid
        contact = e["any_press"] | first["any_press"]
        result[tag] = dict(click=int(good[:N].sum()), point=int(good[N:].sum()),
                           both=int((good[:N] & good[N:]).sum()), touches=int(contact.sum()),
                           flags=bits(good), contacts=bits(contact))
    return result


def judge(d, modes="HF"):
    for row in d["trace"]:
        for name, m in row["runs"].items():
            m["pass"] = bool(m["started_pct"] >= 90 and m["coverage_median"] >= .90
                             and m["accuracy_median_px"] is not None and m["accuracy_median_px"] <= 1
                             and m["stray_median"] <= .05 and m["quiet_pen_pct"] >= 95
                             and m["quiet_pen_pct"] >= row["runs"]["Z"]["quiet_pen_pct"]
                             and m["start_and_finish_pct"] >= 95
                             and min(v["coverage"] for v in m["by_shape"].values()) >= .90)
    for when, panel in d["actions"].items():
        for mode in modes:
            base, variant = panel["A"], panel[mode]
            errors = [abs(variant[k][member] - base[k][member]) for k in "OE" for member in ("click", "point")]
            extra = sum(1 for k in "SW" for a, b in zip(base[k]["contacts"], variant[k]["contacts"])
                        if a == "0" and b == "1")
            variant.update(max_change=max(errors), extra_contacts=extra,
                           retained=bool(max(errors) <= N * .02 and extra == 0),
                           stop=bool(all(variant[k]["touches"] == 0 and
                                         min(variant[k]["click"], variant[k]["point"]) >= .99 * N for k in "SW")))


def store_result(name, result):
    p = HERE / "results" / "R3H"
    p.mkdir(exist_ok=True, parents=True)
    (p / f"{name}.json").write_text(json.dumps(result, allow_nan=False, indent=1) + "\n",
                                     encoding="utf-8", newline="\n")


@torch.inference_mode()
def test(vd, name, device):
    system, c, d = load_agent(name, device)
    net = system.net
    out = dict(name=name, trace=[], actions={}, trials_per_action=N)
    for salt, bench in PANELS:
        net.mode = "A"
        states, level, _ = prepare(system, name, c, d, salt)
        row = dict(salt=salt, bench=bench, runs={}, low=float(level.min()), high=float(level.max()))
        for condition in "AHFZ":
            net.mode = condition
            run = Carry(system, states["Z" if condition == "Z" else "A"])
            row["runs"][condition] = vd.run_bench(run, B=B, T=900, seed=bench)
            assert run.t == 900
            print(name, bench, condition, "done", flush=True)
        out["trace"].append(row)
        store_result(name, out)
    inp = build(int(name[1]))
    for when in TIMING:
        panel = {}
        for condition in "AHF":
            net.mode = condition
            panel[condition] = assess(session(system, inp, when), when)
        out["actions"][when] = panel
        print(name, when, "done", flush=True)
    judge(out)
    store_result(name, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", choices=NAMES)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    opt = ap.parse_args()
    setup(opt.device)
    vd = referee()
    for name in opt.names:
        test(vd, name, opt.device)
