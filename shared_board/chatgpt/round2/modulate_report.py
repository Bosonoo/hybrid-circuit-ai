"""Y1R. Both series of games, fresh current disconnection and retention."""
from pathlib import Path
import argparse
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from route_report import report as primary,summarize,examples,grade,pct
from route_panels import panel,N,DEPTH
from social_report import ORDER
from modulation import EXTRA
from modulate_test import FRESH

DEST = HERE/"results"/"Y1R"
EXPECT = {a:dict(D=True,W=False,L=True,X=False,Q=False,A=a=="C",V=True,R=False,M=True) for a in "CG"}


def decide(first,other,changes):
    a,b = [grade(row,changes) for row in (first,other)]
    c = {k:a[k] and b[k] for k in a}
    c["M"] = all(c[k] and pct(other[k],"both")-pct(other[k+"-off"],"both")>=40 for k in "DL")
    return a,b,c


def report(export=False):
    data,lines = primary(export,prefix="Y1R",updates=16800,expect=None,extra=EXTRA)
    lines.insert(1,"First sample. Salt 314011.")
    lines.append("Second sample. Salt 235399. Off disconnects only modulated feedback.")
    lines.append(lines[4])
    decisions,stats,worlds = {},{},{}
    for name in ORDER:
        info,first,passed,before,after,delta = data[name]
        path = DEST/f"Y1R_{name}_fresh_result.json"
        trace = DEST/f"{name}_fresh.json"
        if export:
            save_json(path,load_json(WORK/path.name),compact=True)
            save_json(trace,load_json(WORK/f"Y1R_{name}_fresh_examples.json"),compact=True)
        r = load_json(path)
        ex = load_json(trace)
        assert r["name"]==name and r["meta"]==info["meta"]
        assert r["meta"]["ended"]<=r["started"]<=r["ended"]
        assert r["quiet"]==20 and r["movement"]==150 and r["salt"]==FRESH
        other = {}
        for k,length in DEPTH.items():
            code = k,int(name[1])
            if code not in worlds:
                worlds[code] = panel(*code,FRESH)
            w = worlds[code]
            assert r[k]["inputs"]==w[3]!=info[k]["inputs"]
            assert r[k]["want"]=="".join(map(str,w[1]))
            assert np.all(w[1][:N]!=w[1][N:])
            modes = ["full"]
            if k=="L":
                modes.extend(["donor","own","voltage","clear"])
            if k in "DL":
                modes.append("cut")
            for m in modes:
                src = "donor" if m=="own" else m
                row = r[k][src]
                if m=="cut":
                    examples(row,dict(example=ex[k]["example"],full=ex[k]["cut"]),"full",w)
                else:
                    examples(row,ex[k],src,w)
                goal = np.roll(w[1],N) if m=="donor" else w[1]
                tag = k+"-off" if m=="cut" else k if m=="full" else m
                z = other[tag] = summarize(row,goal)
                ack = z["ack_count"]
                assert 0<=ack<=2*N*(length+1)
                fields = ("sentence","held","fine","both","pairs","quiet","motion","ink","contact","ack")
                lines.append(f"{name}   {tag:7}  "+" ".join(f"{z[t]:4}" for t in fields)+
                             f"    {ack:6}/{2*N*(length+1):6}")
        a,b,c = decide(first,other,delta)
        assert a==passed
        decisions[name] = a,b,c
        stats[name] = first,other
    lines.append("\nRetention %. paired-M2 T1 named 8/8 M1R P I1 H1-D H1-S Q1-F O1-S O1-D O1-H.")
    for name,(info,_,_,b,a,d) in data.items():
        for label,v in (("before",b),("after ",a),("change",d)):
            lines.append(f"{name} {label} "+" ".join(f"{x:6.2f}" for x in v))
        m = info["meta"]
        lines.append(f"{name} {m['total']} parameters, {m['trainable']} trained, {m['state']} state values.")
    lines.append("Pass by first, second and both. M uses the second cut and both live scores.")
    for arm,forecasts in EXPECT.items():
        for k,pred in forecasts.items():
            def marks(j):
                return "".join("P" if decisions[arm+s][j][k] else "F" for s in "123")
            pair = "  -    -  " if k=="M" else " "+marks(0)+"  "+marks(1)+" "
            ok = marks(2)=="PPP"
            lines.append(arm+" "+k+pair+" "+marks(2)+(" PASS" if ok else " FAIL")+
                         (" RIGHT" if pred==ok else " WRONG"))
        opposite = "G" if arm=="C" else "C"
        lead = min(pct(stats[arm+s][j][k],"both")-pct(stats[opposite+s][j][k],"both")
                   for k in "LX" for s in "123" for j in (0,1))
        ok = lead>=10 and all(decisions[arm+s][2][k] for k in "DLAV" for s in "123")
        lines.append(f"{arm} smallest L or X lead {lead:.3f} points. Comparative criterion "+
                     ("met WRONG" if ok else "missed RIGHT"))
    text = "\n".join(lines)+"\n"
    path = DEST/"digest.txt"
    if export:
        path.write_text(text,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==text
    print(text)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    report(ap.parse_args().export)
