"""Verify and render the previously registered J1 comparisons from saved files."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lessons import WORK, HERE, load_json, save_json


def pct(x, metric="held"):
    return 100*x[metric]/x["n"]


def fraction(v):
    return 100*v[0]/v[1]


def decisions(x, y):
    before, after = (y[k] for k in ("old", "joint"))
    baseline, integrated = x["hand"], x["joint"]
    reach = lambda m: pct(m["single"], "hit")
    quiet = lambda m: pct(m["blank"], "quiet")
    solo = all(reach(m) >= 90 and quiet(m) >= 90 and m["single"]["median"] is not None
               and m["single"]["median"]<=1 for m in (baseline, integrated))
    stream = x["stream"]
    out = dict(single=solo and reach(integrated)>=reach(baseline)-3 and quiet(integrated)>=quiet(baseline)-3,
               named=pct(x["named"])>=85, new=pct(x["new"])>=85,
               shuffle=pct(x["new"])-pct(x["new_shuffle"])>=25,
               favourite=pct(x["memory"])>=85 and pct(x["memory"])-pct(x["erase"])>=25,
               language=all(after["chat"][k]>=before["chat"][k]-5 for k in ("M2", "T1"))
               and after["chat"]["T1"]>=50,
               long=min(after[k]["all8"] for k in ("familiar", "blind"))>=64,
               visual=pct(x["colour"], "exact")>=90,
               quiet=pct(x["chat"], "quiet")>=98,
               continuous=fraction(stream["move"])>=85 and fraction(stream["wait"])>=90)
    out["all"] = all(out.values())
    return out


def render(prefix="J1", export=False, preds=None):
    folder = HERE / "results" / prefix
    if preds is None:
        preds = dict(single=True, named=True, new=False, shuffle=True, favourite=False,
                     language=True, long=True, visual=False, quiet=False, continuous=False)
    stats, lines = {}, [f"{prefix} | Registered three-seed decisions, 384 screens per isolated condition"]
    add = lines.append
    for seed in (1, 2, 3):
        for arm in "CG":
            name = arm+str(seed)
            def read(stage):
                f = f"{prefix}_{name}_{stage}_result.json"
                if export:
                    save_json(folder / f, load_json(WORK / f))
                z = load_json(folder / f)
                assert z["run"]==name and z["stage"]==stage
                return z
            x, y = read("world"), read("language")
            for kind in ("hand", "joint"):
                meta = x[kind]["meta"]
                assert meta["name"]==name and meta["kind"]==kind and meta["updates"]==2400
                assert x[kind]["single"]["n"]==x[kind]["blank"]["n"]==384
            for test in ("named", "new", "memory", "unchanged", "erase", "new_shuffle", "named_shuffle",
                         "chat", "colour"):
                assert x[test]["n"]==384
            assert x["stream"]["move"][1]==96*12 and x["stream"]["wait"][1]==96*9
            base = load_json(folder.parent/"L1R"/f"L1R_{name}_result.json")
            for k in ("chat", "familiar", "blind"):
                assert y["old"][k]==base["mixed" if k=="chat" else k]
            stats[name] = (x, y, decisions(x, y))
        a, b = [stats[arm+str(seed)][0] for arm in "CG"]
        assert all(a[k]==b[k] for k in ("single_checksum", "discrete_checksum", "stream_checksum"))
        assert a["joint"]["meta"]["common"]==b["joint"]["meta"]["common"]==a["hand"]["meta"]["common"]==b["hand"]["meta"]["common"]
        for k in ("hand", "joint"):
            v, w = a[k]["meta"], b[k]["meta"]
            assert v["practice"]==w["practice"]
            assert max(abs(v[m]/w[m]-1) for m in ("trainable", "total"))<.01

    add("Screen hashes, shared practice, paired practice, sizes and speech-only repeat verified.")
    add("Arm   trainable motor only   trainable joint   total joint   state scalars")
    for arm in "CG":
        x = stats[arm+"1"][0]
        j, m = x["joint"]["meta"], x["hand"]["meta"]
        add(f"{arm} {m['trainable']:15d} {j['trainable']:23d} {j['total']:14d} {j['state']:12d}")
    add("\nSingle screen. Hits / median held error in px / blank quiet. All counts out of 384.")
    for name, (x, y, ok) in stats.items():
        row = []
        for k in ("hand", "joint"):
            m = x[k]
            v = m['single']['median']
            row.append(f"{k} {m['single']['hit']:3d} {v if v is None else round(v,4)} {m['blank']['quiet']:3d}")
        add(name+"   "+"   ".join(row))
    add("\nReach and hold on three disks. Counts out of 384.")
    add("Run   named   shuffled   new   shuffled   corrected   unchanged   erased   ended on old")
    for name, (x, y, ok) in stats.items():
        cols = ("named","named_shuffle","new","new_shuffle","memory","unchanged","erase")
        add(name+"  "+" ".join(f"{x[k]['held']:9d}" for k in cols)+f" {x['memory']['ended_at_old']:11d}")
    add("\nTalking. Before/after in %. All eight correct sessions /128. Vision and quiet counts /384.")
    add("Run     M2 before/after       T1 before/after      familiar     group 1   visual   still")
    for name, (x, y, ok) in stats.items():
        changes = [" / ".join(f"{y[k]['chat'][key]:5.2f}" for k in ("old", "joint")) for key in ("M2", "T1")]
        changes += [" / ".join(f"{y[k][key]['all8']:3d}" for k in ("old", "joint")) for key in ("familiar", "blind")]
        add(name+"   "+"      ".join(changes)+f"  {x['colour']['exact']:7d} {x['chat']['quiet']:6d}")
    add("\nContinuous. Each of 96 streams has 12 actions + 9 non-command stretches.")
    add("Run   all actions    wait    named    new    corrected    tell    change    chat")
    for name, (x, y, ok) in stats.items():
        cols = ("move", "wait", "named", "new", "memory", "tell", "correct", "chat")
        add(name+"  "+"  ".join(f"{a:4d}/{b:<4d}" for a,b in [x["stream"][k] for k in cols]))
    for arm in "CG":
        add(f"\n{arm} verdicts. Each seed must pass. Predictions refer to the three-seed result.")
        for k in stats[arm+"1"][2]:
            marks = [stats[arm+s][2][k] for s in "123"]
            decision = "PASS" if all(marks) else "FAIL"
            pred = ("RIGHT" if all(marks)==preds[k] else "WRONG") if k in preds else ""
            add(f"{k:14s} {''.join('P' if b else 'F' for b in marks)}  {decision}   {pred}")
    text = "\n".join(line.rstrip() for line in lines)+"\n"
    if export:
        (folder/"digest.txt").write_text(text, encoding="utf-8", newline="\n")
    else:
        assert (folder/"digest.txt").read_text(encoding="utf-8")==text
    print(text)


if __name__=="__main__":
    render(export="--export" in sys.argv)
