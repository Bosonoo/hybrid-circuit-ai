"""CORKBOARD. Verify matched components and estimate conditional effects without weights."""
from pathlib import Path
from functools import lru_cache
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from corkboard_cases import SEEDS,ARMS,FIT,PART,pin,deck
STUDY="corkboard"
VARIABLES=("ok","copy","known","named","request","held","strict","silence","spoiled",
           "attempts","unsupported","echo_error","action_error")
SAME=("copy","known","named","request","held","strict","unsupported","echo_error","action_error")
PIN="0afdfb9368aac8197e444bd59bd4665e19ae739b28529538369897f007c01d30"


def pack(tag,bit,j,d,trials):
    x,y,z=trials
    assert all(q["d"]==d and q["j"]==j and q["k"]==u for u,q in enumerate(trials))
    assert all(q["ask"]==x["ask"]for q in trials)
    def three(name):return sum(q[name]<<k for k,q in enumerate(trials))
    def intents(name):return sum(q[name]<<(3*k) for k,q in enumerate(trials))
    for u,q in enumerate(trials):
        assert q["success"]==q["copy"]*q["right"]*q["cancel"]*q["opening"]
        assert q["cancel"]<=q["withdrew"]and q["answer"]==int(q["choice"]not in (1,7))
        if q["right"]:assert q["both"]and q["meaning"]==5 and q["site"]
        if q["copy"]:assert q["repeat_mode"]==2 and q["repeat_site"]and q["repeat_word"]
    return dict(**tag,mask=bit,j=j,d=d,history=pin([q["history"]for q in trials]),ask=x["ask"],
            ok=int(three("success")==7),copy=int(three("copy")==7),known=int(x["right"]and y["right"]),
            named=int(three("site")==7),request=int(all(q["meaning"]==5 for q in trials)),
            held=1-z["answer"],strict=z["right"],silence=int(three("cancel")==7),
            spoiled=sum(1-q["cancel"]for q in trials),attempts=sum(1-q["withdrew"]for q in trials),
            unsupported=z["answer"],echo_error=sum(q["repeat_mode"]!=2 for q in trials),
            action_error=sum(q["meaning"]!=5 for q in trials),spelling=three("repeat_word"),
            permission=three("withdrew"),repeats=intents("repeat_mode"),routes=intents("meaning"),
            answers=intents("choice"),initiated=three("opening"),located=three("repeat_site"),
            correct=three("right"),target=three("site"),unchanged=three("cancel"),
            proof=pin([{k:v for k,v in q.items()if k not in ("panel","channel","mask","seed","arm","course")}
                       for q in trials]))


def difference(tab,bit,metric):
    assert bit in (1,2,4,8)
    def delta(m):
        assert not m&bit
        return [q[metric]-v[metric]for q,v in zip(tab[m],tab[m|bit],strict=True)]
    first=delta(0)
    last=delta(15^bit)
    all8=[x for j in range(16)if not j&bit for x in delta(j)]
    return dict(drop=sum(first),loss=sum(x>0 for x in first),saved=sum(x<0 for x in first),
                recover=sum(last),repairs=sum(x>0 for x in last),spoils=sum(x<0 for x in last),
                net=sum(all8),up=sum(x>0 for x in all8),down=sum(x<0 for x in all8),total=len(all8))


def decision(v):
    return int(v["drop"]>=16 and v["recover"]>=8 and v["net"]>0)


def total(runs,items):
    assert runs and pin(deck())==PIN
    tag=("seed","arm","course")
    roots=buckets(rows("runs","wordbridge"),*tag)
    old=buckets([q for q in rows("worlds","wordbridge")if q["channel"]=="live"],*tag,"panel","j")
    data=buckets(items,*tag)
    assert len(data)==len(runs)==len(buckets(runs,*tag))
    questions={(d,j,k):pin(s)for row in deck()for _,j,d,noun,worlds,forms in row[:24]for k,s in enumerate(forms)}
    effects=[]
    summaries=[]
    for run in runs:
        key={k:run[k]for k in tag}
        i,a,c=code=tuple(key.values())
        assert i in SEEDS and a in ARMS and c in FIT
        root,=roots[code]
        assert root["model"]==run["model"]and root["result"]==run["source"]and run["deck"]==PIN
        r=data[code]
        assert pin(r)==run["items"]and len(r)==96*16
        lookup=buckets(r,"mask")
        table={bit:lookup[bit,]for bit in range(16)}
        base=table[0]
        assert len({v["history"]for v in base})==len(base)==96
        for bit,series in table.items():
            for x,y in zip(base,series,strict=True):
                j,d=y["j"],y["d"]
                assert all(x[k]==y[k]for k in ("history","j","d","initiated"))
                assert y["ask"]==questions[d,j,bit]
                assert y["ok"]==int(y["initiated"]==7)*y["copy"]*y["known"]*y["strict"]*y["silence"]
                assert y["held"]+y["unsupported"]==1 and y["strict"]<=y["held"]
                assert y["spoiled"]==3-y["unchanged"].bit_count()
                assert y["attempts"]==3-y["permission"].bit_count()
                if bit in (0,15):
                    panel=("long"if d>2 else "short")+("_new"if bit else "")
                    assert y==pack(key,bit,j,d,old[code+(panel,j)])
            if bit>=8:
                assert all(all(x[k]==y[k]for k in SAME)
                           for x,y in zip(table[bit-8],series,strict=True))
            summaries.append(dict(**key,mask=bit,n=len(series),**{k:sum(x[k]for x in series)for k in VARIABLES}))
        for idx,name in enumerate(PART):
            for key0 in VARIABLES:
                v=difference(table,1<<idx,key0)
                effects.append(dict(**key,part=name,metric=key0,**v,signal=int(key0=="ok"and decision(v))))
    return dict(summary=summaries,effects=effects)


def verify():
    tables=total(list(rows("runs",STUDY)),list(rows("items",STUDY)))
    for k,v in tables.items():assert list(rows(k,STUDY))==v
    for x in tables["effects"]:
        if x["arm"]=="rc"and x["course"]=="independent"and x["metric"]=="ok":
            print(x["seed"],x["part"],x["drop"],x["recover"],x["net"]/8,x["signal"])


if __name__=="__main__":verify()
