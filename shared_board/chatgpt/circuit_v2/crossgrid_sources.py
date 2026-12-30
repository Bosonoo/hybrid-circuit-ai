"""Readers and deterministic text fixtures shared by CROSSGRID replays and recounts."""
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_crossseat_public import STEPS, recipes
import grover_cases as task

DATA = HERE / "metrics"
BASE = "492a6f1653cbeab7e9f7a8db465e4c29f07122b9"
PIN = {"crossseat": "4a3f5f656aad15aaea3515de3631cca77e5bab08f5ff056d167f5e66ff2e855b",
       "grover": "3c2e5825e55b1f59d697d46f7ea6b871e39ce3a469a46c7002a27686131551f6"}
ELECTRIC = ("rc", "raw", "shuffled")
STEPS = tuple(STEPS)
SIDES = (1, 2)


def anchored():
    for label, expected in PIN.items():
        h = sha256()
        for p in sorted(DATA.glob(label+"_*.csv")):
            h.update((p.name+"\n").encode())
            h.update(sha256(p.read_bytes().replace(b"\r\n", b"\n")).digest())
        if h.hexdigest() != expected:
            raise ValueError("Unexpected public source for " + label)


def rows(prefix):
    for p in sorted(DATA.glob(prefix+"_???.csv")):
        with p.open(encoding="utf8", newline="") as inp:
            yield from csv.DictReader(inp)


def key(x):
    return (x["arm"], int(x["seed"]), int(x["step"]))


def read_tables(extras=False):
    # Preserve case order explicitly even if the source table is not sorted.
    observed, masks, ordinary, practice = {}, {}, {}, {}
    for r in rows("grover_series"):
        if int(r["step"]) in STEPS:
            assert key(r) not in practice
            practice[key(r)] = r["practice_answers"].replace(".", "")
    for r in rows("crossseat_masks"):
        v = key(r), r["kind"]
        assert v not in masks
        masks[v] = r["partition"].replace(".", "")
    for prefix in (["crossseat_data", "crossgrid_baba"] if extras else ["crossseat_data"]):
        for r in rows(prefix):
            k, panel, j = key(r), int(r["panel"]), int(r["case"])
            side = (k, panel, j)
            if prefix == "crossseat_data":
                assert ordinary.setdefault(side, r["ordinary"]) == r["ordinary"]
            tag = "complement" if prefix == "crossgrid_baba" else r["kind"]
            where = (k, panel, j, tag)
            assert where not in observed
            observed[where] = r["answers"].replace(".", "")
    assert set(practice) == {(a, i, t) for a in task.MODES for i in range(1, 4) for t in STEPS}
    assert len(ordinary) == len(practice)*229
    assert all(len(v) == 300 for v in practice.values())
    panels = task.deck()
    for k in practice:
        arm = k[0]
        for panel in SIDES:
            for j in range(len(panels[panel])):
                assert (k, panel, j) in ordinary
                for knob in recipes(arm not in ELECTRIC):
                    assert (k, panel, j, knob) in observed
    if extras:
        assert sum(a[-1] == "complement" for a in observed) == 9*len(STEPS)*229
    return observed, masks, ordinary, practice


def export(label, records, write=False, part=1200, folder=DATA):
    assert records
    wanted = set()
    for start in range(0, len(records), part):
        name = f"crossgrid_{label}_{start//part+1:03d}.csv"
        wanted.add(name)
        out = StringIO(newline="")
        w = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records[start:start+part])
        raw = out.getvalue().encode("utf8")
        assert len(raw) < 900000
        p = folder / name
        if write and not p.exists():
            with p.open("xb") as f:
                f.write(raw)
        if p.read_bytes().replace(b"\r\n", b"\n") != raw:
            raise ArithmeticError("mismatched result " + name)
    assert {p.name for p in folder.glob(f"crossgrid_{label}_???.csv")} == wanted
    print(label, len(records), "rows", len(wanted), "files", flush=True)
