"""Portable GRAFTLINE arithmetic against the underlying UNDERSTORY observations."""
import csv,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from graftline import PARTS,MODES
from test_understory_public import table

ROOT=Path(__file__).parent/"metrics"
BINARY="setup old_action old_result same sets mixed missing owned old_tool other_tool tool worker right original_action event valid".split()


def recount(rows):
    seen={}
    for r in rows:
        seed,k,z,j,mode=int(r["seed"]),r["panel"],int(r["z"]),int(r["j"]),r["mode"]
        key=seed,k,z,j,mode
        assert key not in seen and len(r["row"])==len(r["written"])==64
        a={f:int(r[f]) for f in BINARY+["past_answers","match","scenes"]}
        assert all(0<=a[f]<=1 for f in BINARY)
        assert a["sets"]<=min(a["setup"],a["same"])
        assert a["same"]<=min(a["valid"],a["old_action"],a["old_result"])
        assert a["missing"]==int(not(a["old_action"]or a["old_result"]))
        assert a["same"]==int(a["past_answers"]>0)==int(a["match"]>=0)
        assert -1<=a["match"]<24 and a["owned"]<=min(a["same"],a["right"])
        assert a["same"]==max(a["tool"],a["other_tool"])
        assert a["old_tool"]<=a["same"]and a["event"]<=a["original_action"]<=a["right"]
        if k in ("both","items"):assert a["old_tool"]<=a["other_tool"]
        seen[key]=a
    summary=[]
    seeds=sorted({k[0]for k in seen})
    assert len(rows)==len(seeds)*288
    for seed in seeds:
        for k in PARTS:
            for mode in MODES:
                vals=[seen[seed,k,z,j,mode]for z in (0,1)for j in range(12)]
                whole={f:sum(v[f]for v in vals)for f in BINARY}
                flip=sum(a["same"]and a["match"]==b["match"]for a,b in zip(vals[:12],vals[12:]))
                used=Counter(r["match"]for r in vals if r["same"])
                target=int(k in ("both","items")and mode=="free"and whole["same"]>=12 and whole["owned"]>=3)
                summary.append(dict(seed=seed,panel=k,mode=mode,**whole,reversal=flip,distinct=len(used),
                                    common=max(used.values(),default=0),target=target))
    return dict(summary=summary)


def read(part):
    values=[]
    for p in sorted(ROOT.glob("graftline_"+part+"_???.csv")):
        with p.open(newline="",encoding="utf-8-sig")as f:values.extend(csv.DictReader(f))
    return values


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    runs,items=read("runs"),read("items")
    assert 0<len(runs)<=3 and len({r["seed"]for r in runs})==len(runs)and len(items)==288*len(runs)
    under={r["seed"]:r for r in table("runs")}
    for run in runs:
        assert all(run[f]==under[run["seed"]][f]for f in ("exam","repeat","writer"))
        assert run["raw"]==under[run["seed"]]["tapes"]
    key=lambda v:tuple(v[x]for x in ("seed","panel","z","j","mode"))
    src={key(v):v for v in table("items")}
    for v in items:
        q=src[key(v)]
        assert v["right"]==q["right"] and v["original_action"]==q["action"]and v["event"]==q["event"]
    for k,v in recount(items).items():assert read(k)==[{f:str(a)for f,a in r.items()}for r in v]
    print("GRAFTLINE",len(runs),"fits",len(items),"scored branches")
