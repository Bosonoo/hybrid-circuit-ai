"""FLYSTITCH offline scorer. No private weights, biological tables or ML runtime."""
import sys,hashlib,re
from pathlib import Path
from collections import defaultdict,Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_flyfold_public import MEASURES,answer,table
ARMS=("measured","local","tied","gru5","balance","slots","islands","gru49")
LENGTHS=(3,12,24,48,96)
FILES=("events","attempts","fits","steps","receipts","groups","sequence")


def analyse(t):
    previously={tuple(map(int,k["changes"][1:].split("_")))[-3:]for title in ("flymap","flybalance","flyfold")
                for k in table(title,"events")}
    seq=[]
    for r in t["events"]:
        assert len(seq)==r["j"]
        vals=tuple(map(int,r["changes"][1:].split("_")))
        assert len(vals)==96 and all(0<=v<30 for v in vals)
        assert vals[-3:] not in previously
        seq.append(vals)
    assert len(seq)==256 and len({v[-3:]for v in seq})==256
    for a,b in zip(seq[::2],seq[1::2],strict=True):
        assert a[:-3]==b[:-3] and sorted(a[-3:])==sorted(b[-3:])
    targets={n:["".join("abcdef"[answer(i,s[-n:])]for i in range(6))for s in seq]for n in LENGTHS}
    attempts={(r["seed"],r["arm"],r["mode"]):r for r in t["attempts"]}
    old={(r["seed"],r["arm"]):r for r in table("flybalance","fits")}
    old.update({(r["seed"],r["arm"]):r for r in table("flyfold","fits")if r["arm"]=="gru5"})
    stats=defaultdict(list)
    for r in t["steps"]:
        k=r["seed"],r["arm"],r["mode"]
        u=stats[k]
        assert r["step"]==1+len(u)and 0<=r["right"]<=104
        u.append(r)
    ready={}
    changes={}
    for r in t["fits"]:
        i,a,m=k=r["seed"],r["arm"],r["mode"]
        assert k not in ready and attempts[k]["replayed"]==1
        assert i in (1,2,3) and a in ARMS and m in ("short","linked","detached")
        assert m!="detached"or a in ("measured","local")
        assert (r["size"],r["width"])==MEASURES.get(a,MEASURES["local"])[:2]
        o=old[i,a]
        assert (o["course"],o["last"])==(r["old"],r["parent"])
        if m=="short":
            assert not stats[k] and r["last"]==r["parent"]
        else:
            assert len(stats[k])==512 and stats[k][-1]["end"]==r["last"]
            for tag in ("original","new"):
                proof=hashlib.sha256(bytes.fromhex("".join(u[tag]for u in stats[k]))).hexdigest()
                assert r["old"if tag=="original"else"new"]==proof
            assert changes.setdefault(i,r["new"])==r["new"]
        ready[k]=r
    assert len(attempts)==len(t["attempts"]) and len(ready)==sum(x["replayed"]for x in attempts.values())
    unique={}
    def index(r):
        return r["seed"],r["arm"],r["mode"],r["length"]
    groups=defaultdict(list)
    histories=defaultdict(list)
    for k in t["groups"]:groups[index(k)].append(k)
    for k in t["sequence"]:histories[index(k)].append(k)
    got={}
    for receipt in t["receipts"]:
        i,a,m,n=k=index(receipt)
        assert k[:3]in ready and k not in got and n in LENGTHS
        q=receipt["evidence"],receipt["target"]
        assert unique.setdefault(n,q)==q
        yes=[]
        first=Counter()
        six=0
        duplicates=0
        for j,r in enumerate(groups[k]):
            assert r["j"]==j
            expected="".join(targets[n][2*j:2*j+2])
            assert len(expected)==12 and re.fullmatch("[abcdefx]{12}",r["answers"])
            truth=[x==y for x,y in zip(r["answers"],expected)]
            lost=list(map(int,r["first"][1:].split("_")))
            assert len(lost)==12 and all(0<=u<=n+1 for u in lost)
            assert all(v or u<=n for u,v in zip(lost,truth))
            first.update(lost)
            for p in (0,6):
                six+=int(all(truth[p:p+6]))
                ids=r["answers"][p:p+6].replace("x","")
                duplicates+=int(len(set(ids))<len(ids))
            yes+=truth
        assert len(yes)==1536 and len(histories[k])==n+1
        previous=0
        for z,r in enumerate(histories[k]):
            assert z==r["position"] and first[z]==r["first"] and 0<=r["right"]<=1536
            assert 0<=r["six"]<=256-r["duplicates"] and 0<=r["collisions"]<=256-r["six"]
            assert z==0 or r["collisions"]>=histories[k][z-1]["collisions"]
            if z:
                imagined=sum(v[-n+z-1]>=15 for v in seq)*6
                move=(1536-imagined)//3
                assert (r["move"],r["quiet"],r["imagine"])==(move,2*move,imagined)
                p=("move","quiet","imagine")
                assert sum(r[s+"_right"] for s in p)==r["right"]
                assert previous+sum(r[s+"_fixed"]-r[s+"_broken"]for s in p)==r["right"]
            previous=r["right"]
        last=histories[k][-1]
        assert previous==sum(yes)and last["six"]==six and last["duplicates"]==duplicates
        full=[all(yes[j:j+12])for j in range(0,1536,12)]
        got[k]=full
        t["panels"].append(dict(seed=i,arm=a,mode=m,length=n,answers=sum(yes),
             complete=sum(full),six=six,duplicates=duplicates,merged=last["collisions"],unbroken=first[n+1]))
    assert len(got)==len(ready)*len(LENGTHS)
    for (i,a,m,n),v in sorted(got.items()):
        for b,c in ((a,"short"),(a,"detached"),("local","linked"),("balance","linked")):
            if (a,m)==(b,c)or (i,b,c,n)not in got:continue
            u=got[i,b,c,n]
            t["changes"].append(dict(seed=i,arm=a,mode=m,length=n,other=b,control=c,
                repairs=sum(p and not q for p,q in zip(v,u)),spoils=sum(q and not p for p,q in zip(v,u)),
                delta=sum(v)-sum(u)))
    for i in (1,2,3):
        for a in ARMS:
            if not all((i,a,m)in ready for m in ("short","linked")):continue
            value=lambda n,b=a,m="linked":sum(got[i,b,m,n])
            delta=lambda m:min(value(n)-value(n,a,m)for n in (24,48))
            enough=min(value(24),value(48))>=96 and delta("short")>=12 and value(3)-value(3,a,"short")>=-2
            grad=delta("detached")if (i,a,"detached")in ready else -999
            other=[b for b in ARMS if b!=a]
            edge=min(value(n)-value(n,b)for n in (24,48)for b in other)if all((i,b,"linked")in ready for b in other)else -999
            t["decision"].append(dict(seed=i,arm=a,teaching=int(enough),lowest_gain=delta("short"),
                gradient=grad,competition=edge,very_long=int(value(96)>=96),
                measured=int(enough and edge>=12)if a=="measured"and edge!=-999 else -1))


if __name__=="__main__":
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in FILES:t[k]=list(table("flystitch",k))
    assert t["fits"]
    analyse(t)
    for k in ("panels","changes","decision"):assert list(table("flystitch",k))==t[k],k
    print("FLYSTITCH",len(t["attempts"]),len(t["fits"]),len(t["decision"]))
