"""INTERMISSION. Frozen shared author, direct requests, one live history through the last turn."""
from pathlib import Path
import argparse, importlib, sys, time, shutil
sys.path.insert(0, str(Path(__file__).resolve().parent))
import proscenium_run as lab
import intermission_cases as cases
import intermission_cell as cell
import scene_inventory
from loom_counts import rows
from proscenium_run import earlier, identity, sim, sha, setup, pin, torch, read, save
from intermission_cases import ARMS, deck, optical, ORIGINAL, MIXED, SWAPPED

ROOT = "v2intermission29"
PROOF = "2cb28fe33a88ce6cd4ed4d61ff19adae6fcdb2f345ef4796f03d70eecef56e7a"
PHASES = ("check", "exam", "repeat")


def folder(h, i):
    assert h.is_dir() and h.resolve() == h and i in (1, 2, 3)
    d = h / ROOT / str(i)
    assert d.resolve() == d and all(not (p/".git").exists() for p in (d, *d.parents))
    d.mkdir(exist_ok=True, parents=True)
    return d


def guard(d, t, prior=0):
    assert max(time.monotonic() - t, prior) < 3600
    assert shutil.disk_usage(d).free > 17*2**30
    assert sum(p.stat().st_size for p in d.iterdir() if p.is_file()) < 2**30


def code():
    return dict(script=sha(Path(__file__)), design=sha(Path(cases.__file__)),
                cell=sha(Path(cell.__file__)), link=sha(Path(cell.edge.__file__)),
                speech=pin(lab.code()), inventory=sha(Path(scene_inventory.__file__)))


def grouped(fn):
    return scene_inventory.grouped(fn, [importlib.import_module(k) for k in scene_inventory.NODES])


def reference(h, i):
    assert cases.audit(i) == PROOF
    base = [q for q in rows("records", "proscenium") if q["seed"] == i and
            q["course"] == "returning" and q["arm"] == "joint"]
    alternate = [q for q in rows("trials", "gangway") if q["seed"] == i]
    assert [q["n"] for q in base] == list(ORIGINAL)
    assert [q["index"] for q in alternate] == optical()
    ref = {}
    for r in base:
        n = r["n"]
        s = [lab.sealed(lab.path(lab.folder(h, i), "returning", "joint", n, rev)) for rev in (False, True)]
        assert s[0]["proof"] == s[1]["proof"] and s[0]["digest"] == r["digest"]
        v = s[0]["proof"]["value"]
        assert v["facts"] == pin(deck(i)[n])
        ref["normal", n] = (pin(v["history"]), pin(v["checks"]))
    for u in alternate:
        ref["forward", u["index"]] = (u["reader"], u["gates"])
    return ref


def config(h, i, ref):
    g, = [r for r in rows("models", "gangway") if r["seed"] == i]
    prior = grouped(lambda: lab.proof(h, i))
    assert prior["sha"] == g["pack"] and g["n"] == lab.TOTAL
    return dict(seed=i, n=lab.TOTAL, package=prior["sha"], source=grouped(code),
                deck=PROOF, engine=str(torch.__version__), base=pin(sorted(ref.items())))


def trial(actor, unit, d, arm, n, x, stamp):
    hist, checks, pulse = [], [], []
    state = None
    for k, (role, text) in enumerate(x["turns"]):
        if k == len(x["turns"]) - 1:
            assert role == "place" and state is not None
            digest, restart = lab.restore(lab.snapshot(d, "trial", arm, n), state, stamp)
            if stamp is not None:
                state = restart
        unit.samples = []
        unit.offer = None
        start = unit.steps
        answer, state, score = earlier.runline(actor.author, text, state)
        assert unit.steps == start+1 and unit.offer.item() == answer["route"]
        samples = unit.samples
        assert len(samples) == len(answer["ids"]) and samples[0][0] == 0
        changes = [j for j, (_, a, b) in enumerate(samples) if a != b]
        pulse.append(dict(gain=round(unit.offer.item()*1.e6), hits=sum(q[0] > 0 for q in samples),
                          maximum=round(max(q[0] for q in samples)*1.e6), changes=len(changes),
                          first=changes[0]+1 if changes else 0, stamp=pin(samples)))
        unit.offer = unit.samples = None
        hist.append(answer)
        if role == "route":
            checks.append(earlier.examiner(actor.author, score, x["endpoint"]))
    assert len(checks) == int(bool(x["key"]))
    return dict(history=hist, checks=checks, pulse=pulse, snapshot=digest, task=pin(x))


def path(d, arm, n, phase):
    assert phase in PHASES and arm in ARMS and n in cases.PRIOR
    out = d / f"{arm}_{n}_{phase}.json"
    assert out.resolve() == out
    return out


def sealed(d, cfg, ref, arm, n, phase):
    out = lab.sealed(path(d, arm, n, phase))
    pr = out["proof"]
    assert pr["config"] == pin(cfg) and (pr["arm"], pr["n"]) == (arm, n)
    x = deck(cfg["seed"])[n]
    v = pr["data"]
    assert v["task"] == pin(x)
    assert sha(lab.snapshot(d, "trial", arm, n)) == v["snapshot"]
    assert len(v["history"]) == len(v["pulse"]) == len(x["turns"])
    if (arm, n) in ref:
        b = v["checks"][0] if arm == "forward" else v["checks"]
        assert (pin(v["history"]), pin(b)) == ref[arm, n]
    return out


def check(d, cfg, ref):
    stamp = [sealed(d, cfg, ref, k, 18, "check")["digest"] for k in ARMS[:2]]
    return dict(cfg=cfg, stamp=stamp)


@torch.no_grad()
def run(h, i, phase):
    checkonly = phase == "check"
    rev = phase == "repeat"
    d = folder(h, i)
    guard(d, time.monotonic())
    ref = reference(h, i)
    cfg = config(h, i, ref)
    latch = d / "ready.json"
    if checkonly:
        assert code() == cfg["source"]
    else:
        assert read(latch) == check(d, cfg, ref)
    actor, rec = grouped(lambda: lab.load(h, i, "returning", "joint"))
    initial = identity(actor)
    assert rec["sha"] == cfg["package"]
    direction = -1 if rev else 1
    for arm in (ARMS[:2] if checkonly else ARMS[::direction]):
        with cell.linked(actor, arm) as unit, sim.model.routed(actor.author.net, "slow"):
            for block in ([1] if checkonly else list(range(12))[::direction]):
                t0, elapsed = time.monotonic(), 0.
                for n in ([18] if checkonly else list(range(12*block, 12*block+12))[::direction]):
                    guard(d, t0, elapsed)
                    dest = path(d, arm, n, phase)
                    previous = sealed(d, cfg, ref, arm, n, "exam")["proof"] if rev else None
                    if not dest.exists():
                        t = time.monotonic()
                        v = trial(actor, unit, d, arm, n, deck(i)[n], previous["data"]["snapshot"] if rev else None)
                        proof = dict(config=pin(cfg), arm=arm, n=n, data=v)
                        assert previous is None or previous == proof
                        save(dest, dict(proof=proof, digest=pin(proof), seconds=time.monotonic()-t))
                    item = sealed(d, cfg, ref, arm, n, phase)
                    assert previous is None or previous == item["proof"]
                    elapsed += item["seconds"]
                    guard(d, t0, elapsed)
                print("INTERMISSION", i, phase, arm, block, round(elapsed, 2), flush=True)
        assert identity(actor) == initial
    assert cfg["source"] == grouped(code)
    if checkonly:
        verified = check(d, cfg, ref)
        if not latch.exists(): save(latch, verified)
        assert read(latch) == verified
    if rev:
        assert code() == cfg["source"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("home", type=Path)
    p.add_argument("phase", choices=PHASES)
    p.add_argument("seed", type=int)
    a = p.parse_args()
    setup()
    run(a.home, a.seed, a.phase)
