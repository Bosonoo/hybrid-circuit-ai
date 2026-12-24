"""FLYBREAK. Recompute first errors, alternative answers and intervention accounting."""
from collections import defaultdict,Counter
from pathlib import Path
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
from test_flytrace_public import move,OP

ARMS=("local","scramble","broad","cut","slots","gru5","gru49")
EXAMS=("plain","entry","oracle","shift","every","soft")
LOOK="abcdef"


def plans():
    starts=[]
    for r in table("flypulse","events"):
        if r["panel"]=="long":
            assert r["order"]==len(starts)
            starts.append(tuple(int(j)for j in r["changes"][1:].split("_")))
    assert len(starts)==128
    return starts


def assess(t):
    events=plans()
    target=[]
    for k in range(768):
        z=[k%6]
        for j in events[k//6]:z.append(move(z[-1],[j]))
        target.append(z)
    source={(v["seed"],v["arm"]):v["answers"] for v in table("flypulse","trials")
        if v["panel"]=="long"and v["condition"]=="base"}
    book=defaultdict(list)
    for v in t["traces"]:
        assert re.fullmatch("p[abcdefx]{25}",v["route"])and re.fullmatch("p[abcdefx]{6}",v["end"])
        a=book[v["seed"],v["arm"]]
        assert len(a)==v["j"]and v["route"][-1]==v["end"][1]
        a.append(([LOOK.find(c)for c in v["route"][1:]],[LOOK.find(c)for c in v["end"][1:]]))
    for v in t["fits"]:
        i,a=v["seed"],v["arm"]
        tag=dict(seed=i,arm=a)
        assert i in (1,2,3)and a in ARMS and 0<=v["identical"]<=v["close"]<=v["pair"]<=1920
        for k in ("scripts","trace","input","target","parent","distance","exam","replay","evidence"):
            assert re.fullmatch("[0-9a-f]{64}",v[k])
        rows=book.pop((i,a))
        assert len(rows)==768
        plain="".join("abcdefx"[q[-1]]for q,r in rows)
        if a in ARMS[:5]:assert source[i,a]==plain
        pairs=0
        for b in range(128):
            scores=[r[-1]for r,_ in rows[6*b:6*b+6]]
            pairs+=sum(scores[j]>=0 and scores[j]==scores[k]for j,k in OP)
        assert pairs==v["pair"]
        counts=defaultdict(Counter)
        prefix=Counter()
        times=defaultdict(Counter)
        for k,((route,ends),truth)in enumerate(zip(rows,target)):
            seen=False
            for j,(got,correct) in enumerate(zip(route,truth)):
                m=times[j]
                m["correct"]+=int(got==correct)
                first=int(not seen and got!=correct)
                seen=seen or got!=correct
                m["first"]+=first
                if not j:continue
                action=events[k//6][j-1]
                contact=truth[j-1]in OP[action%15]
                typ=("exchange"if action<15 else "imagine")+("_holder"if contact else "_other")
                q=counts[typ]
                q["n"]+=1
                q["first"]+=first
                if route[j-1]==truth[j-1]:
                    q["at_risk"]+=1
                    q["lost"]+=int(got!=correct)
                else:q["recovered"]+=int(got==correct)
            if route[-1]!=truth[-1]:
                prefix["errors"]+=1
                prefix["lost_later"]+=int(any(x==y for x,y in zip(route[:-1],truth[:-1])))
                prefix["late"]+=int(route[21]==truth[21])
                prefix["repaired"]+=int(route[21]==truth[21]and ends[1]==truth[-1])
            if k%12<6:
                other=rows[k+6][0]
                assert route[:22]==other[:22]
                if min(route[-1],other[-1])<0:continue
                x=move(route[-1],reversed(events[k//6][-3:]))
                y=move(other[-1],reversed(events[k//6+1][-3:]))
                if x==y and x!=truth[21] and route[-1]!=other[-1]:
                    prefix["shared"]+=1
                    prefix["agreed"]+=int(x==route[21])
        for j,m in times.items():t["steps"].append(dict(**tag,j=j,**m))
        for typ,q in sorted(counts.items()):
            t["transitions"].append(dict(**tag,kind=typ,**{k:q[k]for k in ("n","first","at_risk","lost","recovered")}))
        assert sum(q["n"]for q in counts.values())==24*768
        real=counts["exchange_holder"]
        im1,im2=counts["imagine_holder"],counts["imagine_other"]
        imagined=im1["at_risk"]+im2["at_risk"]
        harmful=real["lost"]*imagined>(im1["lost"]+im2["lost"])*real["at_risk"]
        t["prefix"].append(dict(**tag,**{k:prefix[k]for k in ("errors","lost_later","late","repaired","shared","agreed")},
            active=int(harmful),few=int(v["identical"]*2<v["pair"]),
            earlier=int(prefix["shared"]>0 and 2*prefix["agreed"]>=prefix["shared"])))
        for c,label in enumerate(EXAMS):
            out=[end[c]==y[-1]for (_,end),y in zip(rows,target)]
            whole=[all(out[j:j+12])for j in range(0,768,12)]
            if c==0:
                base=out[:]
                old=whole[:]
            if c==2:
                for j,(route,end)in enumerate(rows):
                    if route[21]==target[j][21]:assert end[1]==end[2]
            fix=sum(y and not x for x,y in zip(old,whole))
            cost=sum(x and not y for x,y in zip(old,whole))
            assert fix-cost==sum(whole)-sum(old)
            t["results"].append(dict(**tag,exam=label,right=sum(out),whole=sum(whole),gain=fix,loss=cost,
                fixed=sum(y and not x for x,y in zip(base,out)),spoiled=sum(x and not y for x,y in zip(base,out)),
                support=int(c==4 and fix-cost>=8 and fix>=cost*2)))
    assert not book


def check():
    t=defaultdict(list)
    for k in ("fits","traces"):t[k]=list(table("flybreak",k))
    assess(t)
    for k in ("steps","transitions","prefix","results"):assert t[k]==list(table("flybreak",k))
    print("FLYBREAK",len(t["fits"]),len(t["traces"]),sum(v["support"]for v in t["results"]))


if __name__=="__main__":check()
