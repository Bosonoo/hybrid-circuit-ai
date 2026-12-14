"""B1p. Recompute complete single-thread timing distributions and parity checks."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from candidate_package import SCENES,NAMES,DURATION,DIALOGUE

ROOT = HERE/"results"
FOLDER = ROOT/"B1p"


def measure(x):
    assert x and min(x)>0
    times = np.asarray(x,dtype=float)*1.e-6
    mean = float(np.mean(times))
    med,upper,near,top = map(float,np.percentile(times,[50,95,99,100]))
    return dict(mean=mean,median=med,p95=upper,p99=near,worst=top,
                late=int((times>20.).sum()),pass_tick=(upper<=20. and mean<=20.))


def report(export=False):
    records = {}
    lines = ["B1p | Serial CPU loop. One math thread. 320 visible ticks per screen and per seed.",
             "Real elapsed milliseconds. Includes sensing, control and ink. No window repaint or throttle.",
             "Late = over 20 ms. Talk column shows each request/reply calculation in order.",
             "Run  screen       mean   median    p95     p99   worst   late   talk (ms)"]
    last = None
    for name in NAMES:
        f = FOLDER/f"B1_{name}_package_result.json"
        if export:
            save_json(f,load_json(WORK/f.name))
        row = load_json(f)
        src = row["source"]
        assert row["name"]==name and src in ("J2","J2R")
        meta = load_json(ROOT/src/f"{src}_{name}_language_result.json")["meta"]
        assert meta["name"]==name and meta["model_hash"]==row["model_hash"]
        assert meta["total"]==row["parameters"]
        assert len(row["identity"])==len(row["frozen"])==32
        assert sum(row["state"].values())==meta["state"]+12288
        assert row["state"]["gram"]==8192 and row["state"]["coactivity"]==4096
        assert meta["ended"]<=row["started"]<=row["ended"]
        if last:
            assert last<=row["started"]
        last = row["ended"]
        evidence = row["checked"]
        assert evidence["ticks"]==3*DURATION and evidence["messages"]==sum(DIALOGUE)
        assert 0<=evidence["contacts"]<=3*DURATION
        assert set(row["ns"])==set(SCENES)
        if name[0]=="C":
            pair,old = meta,row
        else:
            assert meta["practice"]==pair["practice"] and old["source"]==row["source"]
            assert abs(meta["total"]/pair["total"]-1.)<.01
            assert abs(meta["trainable"]/pair["trainable"]-1.)<.01
            assert old["checked"]["world"]==evidence["world"]
            assert old["identity"]!=row["identity"]
        on_time = True
        for scene,t in zip(SCENES,DIALOGUE):
            sample = row["ns"][scene]
            assert len(sample["messages"])==t and len(sample["ticks"])==DURATION
            summary = measure(sample["ticks"])
            on_time &= summary["pass_tick"]
            display = " ".join(f"{summary[k]:7.3f}" for k in ("mean","median","p95","p99","worst"))
            turns = " ".join(f"{x*1.e-6:.2f}" for x in sample["messages"])
            lines.append(f"{name}   {scene:9} {display}  {summary['late']:3}   {turns}")
        all_ticks = [x for s in SCENES for x in row["ns"][s]["ticks"]]
        total = measure(all_ticks)
        lines.append(f"{name}   {'all':9} "+" ".join(f"{total[k]:7.3f}" for k in
                     ("mean","median","p95","p99","worst"))+f"  {total['late']:3} /{len(all_ticks)}")
        records[name] = dict(P=evidence["exact"] and evidence["perturbed"],
                             S=evidence["resume"] and evidence["rejected"],T=on_time)
        lines.append(f"{name}   {meta['total']} parameters, {sum(row['state'].values())} state values, "
                     f"{row['file_bytes']} bytes, {row['lex']} output symbols, {row['inputs']} inputs.")
    for a in "CG":
        for k in "PST":
            selected = [records[a+s][k] for s in "123"]
            lines.append(f"{a} {k} "+"".join("P" if b else "F" for b in selected)+
                         ("  PASS  RIGHT" if all(selected) else "  FAIL  WRONG"))
    result = "\n".join(lines)+"\n"
    path = FOLDER/"digest.txt"
    if export:
        path.write_text(result,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==result
    print(result)
    return records


if __name__=="__main__":
    report("--export" in sys.argv)
