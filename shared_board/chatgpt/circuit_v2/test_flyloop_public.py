"""Recalculate FLYLOOP paired counts, replay checks and every gate from CSV."""
from collections import defaultdict
from pathlib import Path
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

ARMS = ("local","scramble","broad","cut","vector","gru4","gru49")
TASKS = ("hold","replace","pause","cancel")
DUR = {"long":(64,1280),"new":(24,480),"fast":(24,240),
       "slow":(24,960),"jitter":(24,480),"dense":(48,480)}
DIGEST = re.compile("[a-f0-9]{64}")


def paired(w):
    assert re.fullmatch("x[0-9a-f]{16}",w)
    return int.from_bytes(bytes.fromhex(w[1:]),"little")


def aggregate(t):
    runs={}
    for v in t["runs"]:
        i,a=v["seed"],v["arm"]
        assert i in (1,2,3) and a in ARMS and (i,a) not in runs
        runs[i,a]=v
        assert v["updates"]==384 and float(v["gap"])<1e-4
        assert v["width"]=={"vector":2,"gru4":4}.get(a,49)
        assert v["learned"]=={"vector":64,"gru4":166,"gru49":8626}.get(a,170)
        for k in ("fit","replay","start","last","at100","final","views","course","source","carry","next","discrete"):
            assert DIGEST.fullmatch(v[k])
    courses=defaultdict(set)
    stamps=set()
    for (i,a),v in runs.items():
        courses[i].add(v["course"])
        stamps.add(v["source"])
    assert len(stamps)<=1 and all(len(z)==1 for z in courses.values())
    assert len({k for z in courses.values() for k in z})==len(courses)
    starts=defaultdict(list)
    for v in t["learning"]:
        starts[v["seed"],v["arm"]].append(v)
    assert set(starts)==set(runs)
    for key,rows in starts.items():
        assert [r["update"] for r in rows]==[1,50]+list(range(100,111))+[150,200,250,300,350,384]
        assert rows[-1]["net"]==runs[key]["last"]
    scene=defaultdict(set)
    items={}
    for v in t["tasks"]:
        i,a,s,f,k=(v[x] for x in ("seed","arm","schedule","mode","task"))
        key=(i,a,s,f,k)
        assert (i,a) in runs and k in TASKS and key not in items
        assert (v["total_ticks"],v["total_ms"])==DUR[s]
        assert DIGEST.fullmatch(v["deck"]) and DIGEST.fullmatch(v["output"])
        scene[s].add(v["deck"])
        l,r=paired(v["left"]),paired(v["right"])
        assert v["hit"]==l.bit_count()+r.bit_count()
        assert v["both"]==(l&r).bit_count()
        assert 0<=v["both"]<=v["final"]<=64 and v["both"]<=v["pause"]<=64
        assert v["heading_count"]+v["idle"]==384 or k=="cancel" and v["heading_count"]==0
        assert v["ticks"]<=v["span"]*(128-v["never"])
        assert v["bad_ticks"]<=v["elapsed"]
        items[key]=v
    assert all(len(z)==1 for z in scene.values())
    tracked=defaultdict(list)
    for v in t["drift"]:
        key=tuple(v[x] for x in ("seed","arm","schedule","mode","task"))
        tracked[key].append(v)
    required={key for key in items if key[3]=="normal"}
    assert set(tracked)==required
    for key,rows in tracked.items():
        assert sorted(v["slot"] for v in rows)==list(range(24))
        assert sum(v["n"] for v in rows)==128
        assert sum(v["right"] for v in rows)==items[key]["hit"]
        assert sum(v["active"] for v in rows)==items[key]["heading_count"]
        assert abs(sum(v["mdeg"] for v in rows)-items[key]["mdeg"])<=13
    match={}
    rowsum={}
    count=0
    for i,a in runs:
        for s in DUR:
            modes=["normal","resume","swap"]+(["relabel","severed"] if a=="local" else [])
            for mode in modes:
                records=[items[i,a,s,mode,k] for k in TASKS]
                count+=len(records)
                if mode in ("resume","relabel"):
                    for k,v in zip(TASKS,records):
                        q=items[i,a,s,"normal",k]
                        same=v["left"]==q["left"] and v["right"]==q["right"]
                        if not same or float(v["max_delta"])>1e-4:
                            match[i,a]=0
                row=dict(seed=i,arm=a,schedule=s,mode=mode)
                row.update({k:v["both"] for k,v in zip(TASKS,records)})
                row.update(n=256,total=sum(v["both"] for v in records),
                           earlier=sum(v["bad_ticks"] for v in records),
                           intrusive=records[1]["intrusion"]+records[3]["intrusion"])
                rowsum[i,a,s,mode]=row
                t["panels"].append(row)
    assert len(items)==count
    for i in (1,2,3):
        if not all((i,a) in runs for a in ARMS):
            continue
        p=rowsum[i,"local","long","normal"]
        arms={a:rowsum[i,a,"long","normal"]["total"] for a in ARMS}
        post=rowsum[i,"local","long","severed"]["total"]
        exchange=rowsum[i,"local","long","swap"]["hold"]
        floor=min(p[k] for k in TASKS)
        secondary=min(rowsum[i,"local",s,"normal"][k] for s in DUR if s!="long" for k in TASKS)
        gain=arms["local"]-max(arms[a] for a in ("scramble","cut","broad"))
        loss=max(arms[a] for a in ("vector","gru4"))-arms["local"]
        lost=arms["local"]-post
        sham=min(match.get((i,a),1) for a in ARMS)
        passed=sham and floor>=52 and secondary>=48 and gain>=16 and lost>=16 and exchange>=52 and loss<=6
        t["decision"].append(dict(seed=i,**arms,sham=sham,minimum=floor,other=secondary,
            gain=gain,cut_loss=lost,control_loss=loss,donor=exchange,passed=int(passed)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("runs","learning","tasks","drift"):
        t[k]=list(table("flyloop",k))
    aggregate(t)
    for k in ("panels","decision"):
        assert list(table("flyloop",k))==t[k]
    print("FLYLOOP",len(t["runs"]),t["decision"])


if __name__=="__main__": check()
