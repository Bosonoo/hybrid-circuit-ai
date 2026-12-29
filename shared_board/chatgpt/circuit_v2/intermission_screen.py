"""Repeat twelve optical visits with one more saved current and no change in the guard."""
from pathlib import Path
import sys, time, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import intermission_run as hear
import gangway_run as base
from intermission_run import folder, guard, cell, torch, read, sha, pin, sim, setup, identity, save, deck, optical
from reed_run import fingerprint_arrays

STAGES = ("screen", "desk", "restore")


def config(h, i):
    d = folder(h, i)
    ref = hear.reference(h, i)
    cfg = hear.config(h, i, ref)
    assert read(d/"ready.json") == hear.check(d, cfg, ref)
    fixture, scored = base.validated(h, i)
    assert fixture["pack"] == cfg["package"]
    return dict(seed=i, script=sha(Path(__file__)), author=fixture["author"], pack=fixture["pack"],
                reference=fixture["reference"], n=cfg["n"], speech=pin(cfg),
                control=pin(fixture), forward=pin([a["stamp"] for a, _ in scored]))


def direct(h, i, cfg):
    # Require exact agreement with the earlier controls and repeated direct decisions
    # before opening any new Coupled pixel visits. These are checks, never inputs.
    d = folder(h, i)
    ref = hear.reference(h, i)
    live = hear.config(h, i, ref)
    assert pin(live) == cfg["speech"]
    out = {}
    for arm in ("normal", "forward", "coupled"):
        for n in optical():
            a, b = [hear.sealed(d, live, ref, arm, n, step) for step in ("exam", "repeat")]
            assert a["proof"] == b["proof"]
            if arm == "coupled":
                out[n] = a["proof"]["data"]
    return out


def picture(d, j, stage):
    assert stage in STAGES and 0 <= j < 12 and (stage != "screen" or j == 0)
    p = d / ("trial_keys.npz" if stage == "screen" else f"desk_keys_{j}.npz")
    assert p.resolve() == p
    return p


def path(d, j, stage):
    picture(d, j, stage)
    p = d / f"{stage}_{j}.json"
    assert p.resolve() == p
    return p


def check_arrays(p, turns):
    """Hash native packet, then the same packet without the new state for the no-op control."""
    saved = [r["snapshot"] for r in turns if r["snapshot"] is not None]
    if not saved:
        assert not p.exists()
        return dict(snapshot="none", core="none", file="none", saved_gain=-1)
    with np.load(p, allow_pickle=False) as data:
        a = {k:data[k] for k in data.files}
    record = fingerprint_arrays(a)
    assert [record] == saved
    mode = a["word_mode"]
    assert mode.shape == (1, 5) and np.isfinite(mode).all() and 0 <= mode[0,4] <= 1
    a["word_mode"] = mode[:, :4].copy()
    return dict(snapshot=record, core=fingerprint_arrays(a), file=sha(p),
                saved_gain=round(float(mode[0,4])*1.e6))


def control(old, new):
    assert [r["reply"] for r in new["history"]] == old["control"]
    assert new["nonzero"] == new["maximum"] == 0
    assert new["core"] != "none"
    stripped = [dict(r, snapshot=new["core"] if r["snapshot"] is not None else None)
                for r in new["turns"]]
    assert stripped == old["turns"]


def sealed(d, cfg, j, stage):
    out = read(path(d, j, stage))
    val = out["proof"]
    assert pin(val) == out["stamp"] and val["cfg"] == pin(cfg)
    assert val["j"] == j and val["arm"] == ("normal" if stage == "screen" else "coupled")
    assert val["task"] == pin(base.pictures(cfg["seed"])[j])
    for k, v in check_arrays(picture(d,j,stage), val["turns"]).items():
        assert val[k] == v
    return out


def restored(h, i):
    d = folder(h, i)
    cfg = config(h, i)
    c = sealed(d, cfg, 0, "screen")
    control(base.original.validated(h, i)[0][0], c["proof"])
    expected = direct(h, i, cfg)
    result = []
    for j, n in enumerate(optical()):
        a, b = [sealed(d, cfg, j, stage) for stage in STAGES[1:]]
        v = a["proof"]
        assert v == b["proof"]
        assert expected[n]["history"] == v["history"] and expected[n]["checks"] == [v["internal"]]
        result.append((a,b))
    return cfg, result


def visit(actor, unit, pixels, task, location, replay):
    # Record only the actual electrical events in the desk run. The offer is recovered
    # from the restored speech state by Screen.preview at each subsequent contact.
    samples = []
    def event(_, args, out):
        x, old = args
        v = cell.edge.excitation(x,old,"forward") * cell.scale(unit.offer, unit.mode)
        assert torch.isfinite(v).all() and (v>=0).all() and (v<=24).all()
        if not old.count_nonzero(): assert not v.count_nonzero()
        samples.append((round(unit.offer.item()*1.e6), round(float(v.max())*1.e6)))
    unit.offer = None
    start = unit.steps
    listener = unit.register_forward_hook(event)
    try:
        turns = base.uninterrupted(actor, pixels, task, location, replay)
    finally:
        listener.remove()
    assert samples and unit.steps-start == sum(r["recognised"] for r in turns)
    packet = check_arrays(location, turns)
    seal = pin(turns)
    state, history, scores = None, [], []
    for _, text, _ in task["turns"]:
        unit.offer = None
        z, state, pressure = hear.earlier.runline(actor.author, text, state)
        assert unit.offer.item() == z["route"]
        history.append(z)
        scores.append(pressure.clone())
    unit.offer = None
    assert pin(turns) == seal
    return dict(turns=turns, history=history, pulse=pin(samples), observed=len(samples),
                nonzero=sum(v>0 for _,v in samples), maximum=max(v for _,v in samples), **packet), scores


@torch.no_grad()
def run(h, i, stage):
    assert stage in STAGES
    d = folder(h, i)
    cfg = config(h, i)
    check = stage == "screen"
    replay = stage == "restore"
    prior = base.original.validated(h, i)[0][0]
    guard(d, time.monotonic())
    if not check:
        control(prior, sealed(d, cfg, 0, "screen")["proof"])
        expected = direct(h, i, cfg)
    parent, rec = hear.grouped(lambda: base.load(h,i,"returning","joint"))
    actor = cell.Screen(parent.author, parent.hand, parent.port)
    pixels, ref = sim.atlas(h)
    assert rec["sha"] == cfg["pack"] and ref == cfg["reference"] and identity(actor) == cfg["author"]
    mode = "normal" if check else "coupled"
    step = -1 if replay else 1
    with cell.linked(actor, mode) as unit, sim.model.routed(actor.author.net,"slow"):
        for block in ([0] if check else [0,1][::step]):
            t, elapsed = time.monotonic(), 0.
            for j in ([0] if check else list(range(6*block,6*block+6))[::step]):
                guard(d, t, elapsed)
                task = base.pictures(i)[j]
                n = optical()[j]
                dest = path(d, j, stage)
                if replay: original = sealed(d, cfg, j, "desk")["proof"]
                if not dest.exists():
                    start = time.monotonic()
                    outcome, scores = visit(actor, unit, pixels, task, picture(d,j,stage), replay)
                    # Labels enter only after the visible visit and independent replay.
                    x = deck(i)[n]
                    assert [q[1] for q in task["turns"]] == [q[1] for q in x["turns"]]
                    endpoint, = [hear.earlier.examiner(actor.author, a, x["endpoint"])
                                 for a,(role,_) in zip(scores,x["turns"],strict=True) if role=="route"]
                    v = dict(cfg=pin(cfg), j=j, task=pin(task), arm=mode, internal=endpoint, **outcome)
                    if check: control(prior, v)
                    if replay: assert v == original
                    save(dest, dict(proof=v, stamp=pin(v), seconds=time.monotonic()-start))
                row = sealed(d, cfg, j, stage)
                result = row["proof"]
                if check: control(prior, result)
                else:
                    assert result["history"] == expected[n]["history"]
                    assert [result["internal"]] == expected[n]["checks"]
                if replay: assert result == original
                elapsed += row["seconds"]
                guard(d, t, elapsed)
                print("INTERMISSION",i,stage,j,result["nonzero"],round(elapsed,1),flush=True)
    assert identity(actor) == cfg["author"]
    if replay: restored(h, i)


if __name__ == "__main__":
    setup()
    for idx in sys.argv[3:]: run(Path(sys.argv[1]), int(idx), sys.argv[2])
