"""SPLITREAD. Audit masked reading without text or weights. Keep the original decision."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from splitread_marks import RATINGS
from switchplate_counts import buckets,rows,changed,pin
from report import output

ARMS=("balanced","apart")
BITS=("cast","motive","cause","solved","clear")


def sources():
    active={}
    for name in ("ballotboxrlive","sparekeylive"):
        for x in rows("items",name):
            if x["deck"]!="fresh"or x["panel"]!="split"or x["arm"]!="need":continue
            k=(x["seed"],"balanced"if name=="ballotboxrlive"else "apart",x["j"])
            assert k not in active and k[1]in ARMS
            active[k]=x
    return active


def read_scores(i,deck,n):
    proof,text=RATINGS[i]
    assert proof==deck
    marks=text.split()
    assert len(marks)==n and all(len(v)==5 and set(v)<=set("01")for v in marks)
    return marks


def summary(links):
    assert links
    active=sources()
    groups=buckets(links,"seed")
    items=[];scores=[];pairs=[]
    for (i,),batch in groups.items():
        assert [(v["arm"],v["j"])for v in batch]==[(a,j)for a in ARMS for j in range(48,96)]
        d,={v["deck"]for v in batch}
        n=len({v["card"]for v in batch})
        assert set(v["card"]for v in batch)==set(range(1,n+1))
        marks=read_scores(i,d,n)
        roster={}
        same={};mask={}
        for v in batch:
            j,a,card=v["j"],v["arm"],v["card"]
            x=active[i,a,j]
            assert pin(x)==v["source"]and x["prompt"]==active[i,"balanced",j]["prompt"]
            # Identical actor, site, required switch, effect and text share one mark.
            assert same.setdefault(card,v["identity"])==v["identity"]
            assert mask.setdefault(v["identity"],card)==card
            bits=marks[card-1]
            hit=int(bits=="11111")
            assert v["clean"]==int(x["ready"]and x["done"]and not x["raw"])
            out=dict(seed=i,arm=a,j=j,card=card,strict=x["strict"],**dict(zip(BITS,map(int,bits),strict=True)),
                 passed=hit,canonical=hit*x["matching"],clean=v["clean"],later=x["later"],
                 delivery=hit*v["clean"]*x["later"],loose=hit*(1-x["strict"]),
                 false=x["strict"]*(1-hit))
            items.append(out)
            roster.setdefault(a,[]).append(out)
        for a,data in roster.items():
            tag=dict(seed=i,arm=a)
            sums={k:sum(r[k]for r in data)for k in ("strict",*BITS,"passed","canonical","clean","later","delivery","loose","false")}
            scores.append(dict(**tag,n=len(data),distinct=len({r["card"]for r in data}),**sums,
                groups=sum(all(t["delivery"]for t in data[k:k+4])for k in range(0,48,4)),
                intent=sum(data[k]["delivery"]and data[k+1]["delivery"]for k in range(0,48,2)),
                swap=sum(data[k]["delivery"]and data[k+2]["delivery"]for k in range(48)if not k&2)))
        for a,b in (ARMS,):
            for k in (*BITS,"strict","passed","delivery"):
                pairs.append(dict(seed=i,left=a,right=b,measure=k,
                    **changed(roster[a],roster[b],k)))
    return dict(rated=items,reading=scores,contrast=pairs)


def verify():
    links=list(rows("mask","splitread"))
    for k,v in summary(links).items():
        assert list(rows(k,"splitread"))==v
        if k=="reading":
            for r in v:print("SPLITREAD",r)


def assemble(h):
    from splitread_blind import collect,folder
    import json
    links=[]
    for i in sorted(RATINGS):
        order,data=collect(h,i)
        assert order==[json.loads(v)for v in (folder(h)/f"cards{i}.jsonl").read_text(encoding="ascii").splitlines()]
        proof=pin(order)
        read_scores(i,proof,len(order))
        for a,j,k,receipt in data:
            item=order[k-1]
            identity=pin({s:t for s,t in item.items()if s!="num"})
            clean=int(receipt["ready"]and receipt["done"]and not receipt["raw"])
            links.append(dict(seed=i,arm=a,j=j,card=k,identity=identity,source=pin(receipt),deck=proof,clean=clean))
    products=summary(links)
    for label,data in dict(mask=links,**products).items():output(f"splitread_{label}_001.csv",data)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)==2:assemble(Path(sys.argv[1]))
    verify()
