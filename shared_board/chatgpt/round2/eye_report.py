"""E1 verdicts from the published V10 summary fields only."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from v10_world import BLOBS

SHAPES = ("line","arc","ring","corner","square","triangle","zigzag")
EXPECT = {a:dict(D0=True,D1=True,D2=True,D3=a=="G",E=True,H=False,local=True,image=True) for a in "CG"}
EXPECT["C"]["V"] = False


def reach(x):
    return x["start_and_finish_pct"]


def verdict(row,paired=None):
    x = row["official"]
    kinds = x["by_shape"]
    value = dict(D0=x["started_pct"]>=90.,
                 D1=x["coverage_median"]>=.90 and x["accuracy_median_px"] is not None and x["accuracy_median_px"]<=1.,
                 D2=x["stray_median"] is not None and x["stray_median"]<=.05 and x["quiet_pen_pct"]>=95.,
                 D3=reach(x)>=90.,
                 E=all(kinds[k]["n"] and kinds[k]["coverage"]>=.90 for k in SHAPES),
                 H=bool(kinds["ring"]["n"]) and kinds["ring"]["start_finish_pct"]>=90.,
                 local=reach(row["fresh"])-reach(row["blind"])>=40.-1e-8,
                 image=reach(row["fresh"])-reach(row["live"])>=10.-1e-8)
    if paired is not None:
        g = paired["official"]
        value["V"] = (min(x["started_pct"]-g["started_pct"],reach(x)-reach(g))>=-5.-1e-8 and
                      x["coverage_median"]>=g["coverage_median"]-.05-1e-8 and
                      None not in (x["accuracy_median_px"],g["accuracy_median_px"]) and
                      x["accuracy_median_px"]<=g["accuracy_median_px"]+.30+1e-8)
    return {k:bool(z) for k,z in value.items()}


def show(v,p=2):
    return "-" if v is None else f"{v:.{p}f}"


def render(export=False,prefix="E1",expect=EXPECT,seed=7,probe=41071):
    folder = HERE/"results"/prefix
    lines = [prefix+" | Original V10 runner. Each fit excludes the ring. Decisions at the official returned precision.",
             "200 streams, 1500 ticks per stream. Coverage is within 1.5 px. Distance is in pixels.",
             "Start, combined start and finish, quiet pen and quiet movement in percent. Time is median ms."]
    rows = {}
    for s in "123":
        for a in "GC":
            name = a+s
            f = f"{prefix}_{name}_result.json"
            if export:
                save_json(folder/f,load_json(WORK/f))
            row = rows[name] = load_json(folder/f)
            assert row["name"]==name and row["blobs"]==BLOBS
            assert row["original_seed"]==seed and row["probe_seed"]==probe
            m = row["meta"]
            assert m["name"]==name and m["hold"]=="ring"
            if prefix=="E1":
                assert m["updates"]==6400 and m["cases"]==18432 and m["local"]==512
            if s=="1":
                lines.append(f"{a} {m['trainable']} new parameters, {m['total']} overall, {m['state']} state values")
            for k in ("official","fresh","live","blind"):
                x = row[k]
                assert (x["streams"],x["ticks"],x["seed"])==((200,1500,seed) if k=="official" else (48,900,probe))
                assert set(x["by_shape"])==set(SHAPES) and x["strokes"]==sum(t["n"] for t in x["by_shape"].values())
        c,g = [rows[a+s] for a in "CG"]
        for k in ("practice","bank","updates","cases","local"):
            assert c["meta"][k]==g["meta"][k],k
        for k in ("total","trainable"):
            assert abs(c["meta"][k]/g["meta"][k]-1.)<.01
    lines.append("\nRun    n   start    cov   dist   stray    both  quietP  quietM     ms      jerk")
    order = [a+s for s in "123" for a in "CG"]
    for name in order:
        x = rows[name]["official"]
        lines.append(f"{name}  {x['strokes']:4d}  {x['started_pct']:6.2f} {x['coverage_median']:.4f} "
                     f"{show(x['accuracy_median_px'],3):>6s} {show(x['stray_median'],4):>7s} {reach(x):7.2f}  "
                     f"{x['quiet_pen_pct']:6.2f}  {x['quiet_move_pct']:6.2f} {show(x['ms_median'],0):>6s} "
                     f"{show(x['jerk_median']):>10s}")
    lines.append("\nBy shape. Count / median coverage / percent started and finished")
    for kind in SHAPES:
        for arm in "CG":
            cells = []
            for s in "123":
                m = rows[arm+s]["official"]["by_shape"][kind]
                cells.append(f"{m['n']:3d} / {show(m['coverage'],4)} / {show(m['start_finish_pct']):>6s}")
            lines.append(f"{kind:10s} {arm}   "+"     ".join(cells))
    lines.append("\nFresh 48 streams x 900 ticks. Both % with memory, without the local view and with the live view alone")
    all_marks = {}
    for name in order:
        r = rows[name]
        v = [r[k] for k in ("fresh","blind","live")]
        lines.append(name+"   "+"    ".join(f"{reach(z):6.2f} of {z['strokes']:3d}" for z in v))
        all_marks[name] = verdict(r,rows["G"+name[1]] if name[0]=="C" else None)
    lines.append("")
    for arm,pred in expect.items():
        for k,expected in pred.items():
            v = [all_marks[arm+s][k] for s in "123"]
            lines.append(f"{arm} {k:6s} {''.join('P' if a else 'F' for a in v)} "
                         f"{'PASS' if all(v) else 'FAIL'} {'RIGHT' if all(v)==expected else 'WRONG'}")
    text = "\n".join(lines)+"\n"
    path = folder/"digest.txt"
    if export:
        path.write_text(text,encoding="utf-8",newline="\n")
    else:
        assert text==path.read_text(encoding="utf-8")
    print(text)


if __name__=="__main__":
    render("--export" in sys.argv)
