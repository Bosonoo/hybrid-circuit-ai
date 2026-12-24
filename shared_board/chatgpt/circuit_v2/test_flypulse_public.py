"""FLYPULSE. Independent notebook movement and intervention counts, standard library only."""
from collections import defaultdict
from pathlib import Path
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
from test_flyswap_public import answer

ARMS=("local","scramble","broad","cut","slots")
PANELS=("transfer","six","long")
TIMES=("start","first","second","third","following","idea")
BASE=("base","avh","avr","avboth","sendh","sendr","sendboth")


def group(t):
    source=defaultdict(list)
    for s in t["events"]:
        k=s["panel"]
        assert k in PANELS and s["order"]==len(source[k])
        v=list(map(int,s["changes"][1:].split("_")))
        assert all(0<=x<30 for x in v)
        assert len(v)=={"transfer":3,"six":6,"long":24}[k]
        source[k].append(v)
    if not source:return
    assert not {tuple(v[-3:]) for v in source["long"]}&set(map(tuple,source["transfer"]))
    expected={}
    for k in PANELS:
        deck=source[k]
        assert len(deck)==(128 if k=="long" else 256)
        for a,b in zip(deck[::2],deck[1::2]):
            assert a[:-3]==b[:-3] and sorted(a[-3:])==sorted(b[-3:])
            assert sum(answer(i,a)!=answer(i,b) for i in range(6))==3
        expected[k]=[answer(i,v) for v in deck for i in range(6)]
    pairs=set()
    for x in t["fits"]:
        key=x["seed"],x["arm"]
        assert key not in pairs and key[0] in (1,2,3) and key[1] in ARMS
        pairs.add(key)
        assert all(re.fullmatch("[0-9a-f]{64}",x[m]) for m in ("code","parent","fromfit","verified","exam","replay"))
    rows={}
    for z in t["trials"]:
        i,a,k,u=(z[j] for j in ("seed","arm","panel","condition"))
        assert (i,a) in pairs and k in PANELS and u in BASE+(TIMES if k=="transfer" else ())
        key=i,a,k,u
        assert key not in rows
        assert set(z["answers"])<=set("abcdefx")
        assert len(z["answers"])==len(expected[k])
        rows[key]=z
    ranges=defaultdict(list)
    for v in t["profile"]:
        lab=v["seed"],v["arm"],v["panel"]
        assert v["tick"]==len(ranges[lab])
        assert min(float(v[n])for n in ("h","r","state"))>=0
        ranges[lab].append(v)
    mark={}
    for i,a in sorted(pairs):
        for k in PANELS:
            assert len(ranges[i,a,k])==(len(source[k][0])+1)*4
            original=rows[i,a,k,"base"]
            def compare(label):
                return ["abcdef".find(m)for m in rows[i,a,k,label]["answers"]]
            old=compare("base")
            goal=expected[k]
            donor=[goal[j//6*6+(j+3)%6] for j in range(len(goal))]
            was=[x==y for x,y in zip(old,goal)]
            for u in BASE+(TIMES if k=="transfer"else ()):
                v=rows[i,a,k,u]
                now=compare(u)
                ok=[x==y for x,y in zip(now,goal)]
                pairs_ok=sum(all(ok[b:b+12])for b in range(0,len(ok),12))
                gain=sum(new and not past for past,new in zip(was,ok))
                loss=sum(past and not new for past,new in zip(was,ok))
                assert sum(ok)==sum(was)+gain-loss
                if u=="avboth":
                    assert float(v["offdiag"])<=1.e-5
                if u=="base":assert max(float(v[n])for n in ("effect","changeh","changer"))==0
                if a=="cut" and u in ("avr","sendr"):
                    assert v["logits"]==original["logits"] and float(v["changer"])==0
                q=dict(seed=i,arm=a,panel=k,condition=u,cases=len(goal),answers=sum(ok),groups=len(goal)//12,
                       complete=pairs_ok,repaired=gain,spoiled=loss,moved=sum(x!=y for x,y in zip(old,now)),
                       follows=sum(x==y for x,y in zip(now,donor)),ties=now.count(-1))
                t["panels"].append(q)
                mark[i,a,k,u]=pairs_ok
        counts={k:mark[i,a,"transfer",k] for k in BASE+TIMES}
        timing=counts["first"]-min(counts["third"],counts["following"])
        loss=counts["base"]-counts["avh"]
        long=mark[i,a,"long","base"]
        short=int(counts["base"]>=96)
        yes=short and a=="cut" and loss>=64 and counts["base"]==counts["avr"] and counts["avboth"]<=1
        t["decisions"].append(dict(seed=i,arm=a,**counts,six=mark[i,a,"six","base"],
                         long=long,loss=loss,late=timing,precondition=short,shared=int(yes),
                         concentrated=int(a=="cut" and short and timing>=32),persistent=int(long>=48)))


def check():
    t=defaultdict(list)
    for k in ("events","fits","trials","profile"):t[k]=list(table("flypulse",k))
    group(t)
    for k in ("panels","decisions"):assert list(table("flypulse",k))==t[k]
    print("FLYPULSE",len(t["fits"]),[(q["seed"],q["long"],q["loss"],q["late"]) for q in t["decisions"] if q["arm"]=="cut"])


if __name__=="__main__":check()
