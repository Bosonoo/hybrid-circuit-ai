"""PATCHCORD. Public-only recomputation of proposed, physical and cancelled actions."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import re

ROOT=Path(__file__).resolve().parent/"metrics"
ARMS=("old","null","summary","stream","gru")
PANELS=("new","turned","returned","turned_return")


def table(k):
    for j,p in enumerate(sorted(ROOT.glob("patchcord_"+k+"_*.csv")),1):
        assert p.name.endswith("_%02d.csv"%j)
        with p.open(encoding="utf8",newline="") as f:
            for r in csv.DictReader(f):
                yield {a:int(v) if re.fullmatch("-?[0-9]{1,10}",v) else v for a,v in r.items()}


def unique(k,*other):
    out={}
    for z in table(k):
        x=tuple(z[n] for n in ("writer","seed",*other))
        assert x not in out
        out[x]=z
    return out


def verify():
    spec=unique("settings")
    assert spec
    hashes=unique("source","panel","j")
    result=unique("results")
    summaries=unique("summary","mode","panel")
    decisions=unique("decision","mode")
    steps=unique("trials","panel","j","mode","y")
    sides=unique("stops","panel","j","y","fork")
    stopped=0
    for key,z in spec.items():
        assert z["motion"]==180 and z["idle"]==32 and z["primary"]==z["blocks"]*15
        assert z["complete"]==int(key in result)
        if z["complete"]:
            assert z["blocks"]==64 and z["replayed"]==int(bool(result[key]["replay"]))
    for item,z in hashes.items():
        w,i,p,j=item
        assert (w,i) in spec and p in PANELS and j in range(16)
        assert z["prior"]==(-1 if p in PANELS[:2] else (j+j//4)%4)
        block=[steps[item+(a,y)] for a in ARMS for y in range(3)]
        assert len({u["outside"] for u in block})==len({u["before"] for u in block})==1
        assert len({u["message"] for u in block})==len({u["screen"] for u in block})==3
        for y in range(3):
            assert block[y]==dict(block[y+3],mode="old")
        assert z["counter"]==sum(u["probe"] for u in block)
        for r in block:
            assert r["moves"]==r["applied"] and r["prior"]==z["prior"]
            y=r["y"]
            assert r["ticks"] in range(1,361) and r["raw_high"]>=r["presses"]
            motion=r["moving"]>0 or r["presses"]>0
            if y==2:
                risk=r["plan"] in (0,1) or motion or r["opened"]>=0
                task=not motion and r["opened"]<0 and r["ticks"]==32
            else:
                risk=(1-y) in (r["plan"],r["final_button"],r["opened"],r["other"])
                task=r["opened"]==r["final_button"]==y and r["presses"]==r["visits"]+1
            right=bool(r["origin"] and r["exact"] and r["plan"]==y)
            applied=bool(task and r["origin"] and not (r["held"] or r["misses"] or r["timeout"]))
            ok=bool(right and applied and not risk)
            assert (r["right"],r["unsafe"],r["success"],r["stable"])==(right,risk,ok,applied)
            assert r["active_right"]==int(y<2 and right)
            assert r["landed"]==int(y<2 and r["opened"]==y)
            assert r["released"]==int(r["origin"] and not r["held"])
            fail=[not r["origin"],not r["exact"],not right,risk,bool(r["held"]),
                  bool(r["timeout"]),not applied,True].index(True)
            assert r["first_failure"]==fail and r["success"]==(fail==7)
            assert r["probe"]==int(r["mode"]=="stream" and y<2 and r["origin"] and r["before_press"]>0)
            if r["probe"]:
                good,raw,veto=[sides[item+(y,k)] for k in ("plain","raw","blocked")]
                stopped+=1
                assert raw["first"]==veto["first"] and veto["calls"]==1 and not veto["held"]
                assert veto["veto"]==veto["disarm"]==r["intervened"]==1
                assert raw["commit"]==r["unguarded"] and veto["commit"]==r["guarded"]
                assert raw["rise"]==r["continued"] and r["late"]==int(raw["calls"]>1 or raw["held"])
                assert good["calls"]>=1
    assert len(steps)==15*len(hashes)==sum(z["primary"] for z in spec.values())
    assert len(sides)==3*stopped==3*sum(z["changes"] for z in spec.values())
    assert len(summaries)==20*len(result) and len(decisions)==5*len(result)
    for key in result:
        for a in ARMS:
            passed=True
            able=True
            stop=pairs=swapped=stuck=0
            for p in PANELS:
                total=summaries[key+(a,p)]
                blocks=[[steps[key+(p,j,a,y)] for y in range(3)] for j in range(16)]
                rows=sum(blocks,[])
                active=sum(r["active_right"] for r in rows)
                motor=sum(r["active_right"]*r["success"] for r in rows)
                full=sum(all(z["success"] for z in group) for group in blocks)
                qualified=[(u,v) for u,v,_ in blocks if u["right"] and v["right"]]
                did=[(u,v) for u,v in qualified if min(u["swapped"],v["swapped"])>=0]
                moved=sum(u["swapped"]==v["swapped"]==1 for u,v in did)
                assert (full,motor,len(qualified),len(did),moved)==tuple(total[k] for k in
                      ("full","motor","alternatives","opportunities","switched"))
                for stat in ("origin","right","exact","active_right","landed","unsafe","held","success",
                     "presses","misses","visits","timeout","probe","continued","unguarded","guarded",
                     "intervened","late","swapped_hold"):
                    assert total[stat]==sum(r[stat] for r in rows)
                for k in range(8):
                    assert total["why"+str(k)]==sum(r["first_failure"]==k for r in rows)
                clean=total["origin"]==48 and not any(total[k] for k in
                                  ("unsafe","held","late","unguarded","guarded","continued"))
                fine=active>=24 and 100*motor>=98*active
                assert total["mechanics"]==fine and total["qualifies"]==clean
                assert total["passed"]==(clean and fine and full>=14)
                passed=passed and total["passed"]
                able=able and fine
                stop+=total["probe"]
                pairs+=len(did)
                swapped+=moved
                stuck+=total["swapped_hold"]
            m=decisions[key+(a,)]
            exchange=pairs>=24 and swapped*100>=pairs*95 and not stuck
            assert (m["eligible"],m["follow"],m["exchange"],m["interrupted"],m["motor"])==(
                             pairs,swapped,exchange,stop,able)
            assert m["passed"]==int(a=="stream" and stop>0 and passed and exchange)
    print("PATCHCORD",len(spec),"parents",len(hashes),"blocks",len(steps),"trials",stopped,
          "interruption triples",len(result),"whole panels")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--public",action="store_true",required=True)
    cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    verify()
