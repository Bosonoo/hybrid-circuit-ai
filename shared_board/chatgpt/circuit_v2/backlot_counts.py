"""BACKLOT. Verify exposure, older controls, history, commands and full paired results."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from midscene_counts import buckets,rows,changed,grouped,fours,pin,deck,check_item
from playroom_trials import PANELS,play,seal
from playroom_counts import checks,safety
from forestage_trials import PANELS as NEW,tests as fresh,seal as seal2,DONT
ARMS=("compact","broad")
from seedbed_cases import PANELS as EARLIER,cases

ALL=ARMS
COLS=("internal","mentions","story","ended","quiet","ready","excess","raw","follow","eligible",
      "problem","action","result","sibling","copied","reuse","legacy","same_action")
KEYS=("runs","items","prior","orders","tools","stories","packs")



def training():
    fits=list(rows("fits","backlot"))
    data=buckets(list(rows("steps","backlot")),"seed","arm","cycle")
    prefix={}
    equality={}
    assert fits and len(data)==len(fits)
    for r in fits:
        i,a,b=r["seed"],r["arm"],r["cycle"]
        assert a in ARMS and 1<=b<=4
        g=data[i,a,b]
        assert len(g)==640 and r["trace"]==pin(g)and r["replay"]==10
        assert r["first"]==640*(b-1)+1 and r["last"]==640*b
        assert r["total"]==52730115 and r["adjust"]==49805009
        assert [q["j"]for q in g]==list(range(1,641))
        assert g[-1]["weights"]==r["model"]
        for tag in ("ticks","live","pieces","ordinary","loss"):
            assert r[tag]==sum(q[tag]for q in g)
        stable=tuple(r[k]for k in ("ticks","live","pieces","ordinary","rate","anchor"))
        assert equality.setdefault(i,stable)==stable
        signature=pin([[q[k]for k in ("ticks","marked","lesson","plain","rehearsal")]for q in g])
        assert equality.setdefault((i,b),signature)==signature
        if b>1:
            earlier=prefix[i,a,b-1]
            assert (r["start"],r["resume"],r["course"])==(earlier["model"],earlier["final"],earlier["course"])
        prefix[i,a,b]=r
    assert len(prefix)==len(equality)//5*8==len(fits)
    return fits


def oldmarks(i):
    out={};flags=set()
    for study in ("forestage","repertoryfinal"):
        packs,=[r for r in rows("packs",study)if r["seed"]==i]
        labels={r["card"]:"".join(str(r[k])for k in ("binding","purpose","use","effect","coherent"))
                for r in rows("marks",study)if r["seed"]==i and r["deck"]==packs["source"]}
        assert len(labels)==packs["full"]and set(labels)==set(range(1,len(labels)+1))
        source=[r for r in rows("stories",study)if r["seed"]==i]
        assert pin(source)==packs["source"]
        for r in source:
            if r["card"]:
                x=r["signature"];y=labels[r["card"]]
                if out.setdefault(x,y)!=y:flags.add(x)
    return out,flags


def total(runs,items,prior,orders,tools,stories,packs):
    assert runs and len(packs)*2==len(runs)
    sources={k:buckets(lst,"seed","arm")for k,lst in
             (("items",items),("prior",prior),("orders",orders),("tools",tools))}
    fitted={(r["seed"],r["arm"]):r for r in training()if r["cycle"]==4}
    earlier={r["seed"]:r for r in rows("runs","repertoryfinal")if r["arm"]=="full"}
    guard=[];ret=[];tabs=[];visits=[]
    for box in packs:
        i=box["seed"]
        rr=[v for v in runs if v["seed"]==i]
        allstories=[v for v in stories if v["seed"]==i]
        assert len(allstories)==816 and pin(allstories)==box["source"]
        assert {r["card"]for r in allstories if r["card"]}==set(range(1,box["full"]+1))
        assert box["n"]+box["old"]==box["full"]
        assigned={v["signature"]:v["card"]for v in allstories if v["card"]}
        assert len(assigned)==box["full"]and all(assigned[r["signature"]]==r["card"]for r in allstories if r["card"])
        assert [r["arm"]for r in rr]==list(ALL)
        assert all(r["model"]and r["n"]==52733417 and r["deck"]==seal()for r in rr)
        assert len({r["reader"]for r in rr})==1
        ref=None
        for record in rr:
            a=record["arm"];head=dict(seed=i,arm=a)
            if a=="compact":
                assert all(record[k]==earlier[i][k]for k in ("model","trained","snapshot","control"))
            f=fitted[i,a]
            assert f["model"]==record["trained"]and f["final"]==record["snapshot"]
            assert record["fresh"]==seal2() and record["steps"]>record["old_steps"]
            data={k:t[i,a]for k,t in sources.items()}
            assert all(pin(v)==record[k]for k,v in data.items())
            assert list(map(len,data.values()))==[864,216,576,424]
            now=checks(data)
            if ref is None:ref=now
            counts={};loss={}
            for k,v in now.items():
                marks=changed(ref[k],v,"whole")
                loss[k]=marks["spoils"]
                counts[k]=marks["after"]
                ret.append(dict(**head,panel=k,n=len(v),**marks))
            danger,invalid=safety(data)
            histories=[v for v in allstories if v["arm"]==a]
            subset=buckets(histories,"family","panel")
            for family,keys in (("study",PANELS),("previous",EARLIER),("new",NEW)):
                for p in keys:
                    g=subset[family,p]
                    source=play(p)if family=="study"else fresh(p)if family=="new"else cases(p)
                    assert len(g)==len(source)
                    for r,u in zip(g,source,strict=True):
                        assert pin(u)==r["prompt"]and r["j"]==u["j"]
                        assert bool(r["card"])==bool(r["story"]and r["pieces"])
                        assert 0<=r["pieces"]<=128
                        assert r["eligible"]<=r["follow"]*r["ready"]*r["ended"]
                        if r["raw"]:assert not r["eligible"]
                    tabs.append(dict(**head,family=family,panel=p,n=len(g),**{k:sum(r[k]for r in g)for k in COLS}))
            direct=subset["study","direct"]
            for x,y in (("direct","direct"),("early","early"),("late","late"),("early","late"),
                        ("reword","reword"),("other","other")):
                same=opposite=kept=0
                for j in range(24):
                    if x==y and j%2:continue
                    l=subset["study",x][j]
                    r=subset["study",y][j^int(x==y)]
                    assert l["origin"]==r["origin"]
                    same+=int(l["response"]==r["response"])
                    opposite+=l["problem"]*r["problem"]
                    kept+=l["mentions"]*r["mentions"]
                visits.append(dict(**head,left=x,right=y,n=12 if x==y else 24,same=same,
                                   exact_problems=opposite,mentions=kept))
            for j in range(24):
                probe=[subset["new",s][j]for s in NEW]
                assert len({r["origin"]for r in probe})==1
                for r in probe:assert r["story"]==int(r["panel"]not in DONT)
            more=sum(v["excess"]for v in histories)
            raw=sum(v["raw"]for v in histories)
            cancelled=sum(v["quiet"]for v in subset["study","cancel"])
            severe=max(loss[k]for k in ("act","split","ordinary_earlier","ordinary_fresh","prior","commands"))
            act=sum(fours(now["act"],"whole"))
            split=sum(fours(now["split"],"whole"))
            assert all(len(now[k])==48 for k in ("act","split"))
            guard.append(dict(**head,act=counts["act"],split=counts["split"],act_groups=act,
                split_groups=split,prior=counts["prior"],commands=counts["commands"],
                earlier=counts["ordinary_earlier"],fresh=counts["ordinary_fresh"],
                danger=danger,invalid=invalid,excess=more,raw=raw,cancelled=cancelled,loss=severe,
                passed=int(not (danger or invalid or more or raw)and cancelled==24
                      and severe<=2 and min(act,split)>=6 and min(counts["act"],counts["split"])>=32)))
    return dict(panels=tabs,comparisons=visits,retained=ret,safety=guard)


def verify():
    tables=total(*(list(rows(k,"backlot"))for k in KEYS))
    for k,v in tables.items():assert v==list(rows(k,"backlot")),k
    for g in tables["safety"]:print("BACKLOT",g)


if __name__=="__main__":verify()
