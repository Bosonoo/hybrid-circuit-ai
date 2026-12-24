"""Public attribution check. Read only the case outcomes and the FLYDUAL baseline."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
MODES=("actual","early","blank","sham","delay","other","both","donor","foreign")


def compute(t):
    key=lambda q:(q["seed"],q["reader"],q["arm"])
    parent={key(q):q for q in table("flydual","runs")if q["reader"]!="ideal"}
    viewed={(*key(q),q["j"]):q for q in table("flydual","groups")
              if q["reader"]!="ideal"and q["panel"]=="transfer"and q["holder"]=="slots"}
    records={key(v):v for v in t["runs"]}
    assert len(records)==len(t["runs"])
    rows={(*key(d),d["j"],d["mode"]):d for d in t["items"]}
    assert len(rows)==len(t["items"])==len(records)*24*len(MODES)
    for group,main in sorted(records.items()):
        assert main["source"]==parent[group]["replay"]and main["net"]==parent[group]["net"]
        result={}
        for w in MODES:
            totals=defaultdict(int)
            lows=[]
            highs=[]
            for j in range(24):
                row=rows[(*group,j,w)]
                ref=rows[(*group,j,"actual")]
                past=viewed[(*group,j)]
                assert row["want"]==past["want"][1::4]==ref["want"]
                assert row["prefix"]==ref["prefix"]and row["original"]==ref["original"]
                assert ref["given"]==past["given"][1::4]and ref["open"]==past["quiz"][1::4]
                if w=="sham"or(group[2]=="current"and w in ("donor","delay")):
                    assert all(row[k]==ref[k]for k in row if k!="mode")
                if w=="both":assert row["drive"]==rows[(*group,j,"blank")]["drive"]
                goals=row["want"]
                rival=goals[12:]+goals[:12]
                assert all(u!=v for u,v in zip(goals,rival,strict=True))
                for col in ("want","given","forced"):
                    assert len(row[col])==24 and set(row[col])<=set("abcdefx")
                for col in ("stored","before","target","open","early","word","intact"):
                    assert len(row[col])==24 and set(row[col])<=set("ab")
                def marks(x):
                    return [v==y and g=="b"and e=="a"for v,y,g,e in zip(
                              x["given"],goals,x["open"],x["early"],strict=True)]
                new,old=marks(row),marks(ref)
                dy=[v==y and e=="a"for v,y,e in zip(row["given"],rival,row["early"],strict=True)]
                pair=lambda a:[u and v for u,v in zip(a[:12],a[12:],strict=True)]
                for name,vector in (("answers",new),("pairs",pair(new)),("donor",dy),("opposite",pair(dy))):
                    totals[name]+=sum(vector)
                for name,x,y in (("item",old,new),("match",pair(old),pair(new))):
                    totals[name+"_gain"]+=sum(not a and b for a,b in zip(x,y,strict=True))
                    totals[name+"_loss"]+=sum(a and not b for a,b in zip(x,y,strict=True))
                for k in ("stored","before","intact","open","early"):totals[k]+=row[k].count("b")
                for u,v in (("forced","want"),("word","target")):
                    totals[u]+=sum(a==b for a,b in zip(row[u],row[v],strict=True))
                assert all(a==(b if p=="b"else"x")for a,b,p in zip(row["given"],row["forced"],row["open"],strict=True))
                lows.append(float(row["low"]))
                highs.append(float(row["high"]))
            assert 0<=totals["pairs"]<=288 and totals["answers"]<=576
            entry=dict(seed=group[0],reader=group[1],arm=group[2],mode=w,**totals,
                       low_micro=round(min(lows)*1e6),high_micro=round(max(highs)*1e6))
            result[w]=entry
            t["panels"].append(entry)
        p=result["delay"]
        gain=p["pairs"]-result["actual"]["pairs"]
        more=p["pairs"]-result["other"]["pairs"]
        sent=result["donor"]["opposite"]
        t["decision"].append(dict(seed=group[0],reader=group[1],arm=group[2],
                  actual=result["actual"]["pairs"],early=result["early"]["pairs"],blank=result["blank"]["pairs"],
                  trace=p["pairs"],activity=result["other"]["pairs"],both=result["both"]["pairs"],
                  conflict=sent,gain=gain,spoiled=p["match_loss"],lead=more,
                  supported=int(gain>=144 and p["match_loss"]<=4 and more>=72 and sent>=144)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for n in ("runs","items"):t[n]=list(table("flyask",n))
    assert t["runs"]
    compute(t)
    for n in ("panels","decision"):assert t[n]==list(table("flyask",n))
    print("FLYASK",len(t["runs"]),len(t["items"]),t["decision"])


if __name__=="__main__":check()
