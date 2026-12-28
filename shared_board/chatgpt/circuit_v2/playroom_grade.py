"""PLAYROOM. Do both purposes work? Count errors on all proposals, including no story."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from playroom_marks import RATINGS
from playroom_counts import verify,rows,buckets,ALL,OLD,changed,pin
from report import output

BITS=("binding","purpose","use","effect","coherent")
SCORES=(*BITS,"credible","follow","complete","reuse","copied","legacy","novel")


def grade():
    verify()
    book={r["seed"]:r for r in rows("packs","playroom")}
    scope={(v["seed"],v["arm"]):v for v in rows("safety","playroom")}
    scores=[];cases=[];table=[];contrasts=[];gates=[]
    for i,(checksum,items)in sorted(RATINGS.items()):
        pack=book[i];values=items.split()
        assert checksum==pack["cards"]and len(values)==pack["n"]and all(len(s)==5 and set(s)<={"0","1"}for s in values)
        for j,s in enumerate(values,1):
            scores.append(dict(seed=i,deck=checksum,card=j,**dict(zip(BITS,map(int,s),strict=True))))
        linked=[r for r in rows("stories","playroom")if r["seed"]==i]
        assert pin(linked)==pack["source"]
        bucket={}
        for r in linked:
            if not r["story"]:continue
            a,p,f,j=r["arm"],r["panel"],r["family"],r["j"]
            s=values[r["card"]-1]if r["card"]else "00000"
            ok=int(s=="11111")
            ready=r["eligible"]*ok
            row=dict(seed=i,arm=a,family=f,panel=p,j=j,card=r["card"],
                **dict(zip(BITS,map(int,s),strict=True)),credible=ok,follow=r["follow"],complete=ready,
                reuse=ready*r["reuse"],copied=ready*r["copied"],legacy=ready*r["legacy"],
                novel=int(ready and not r["reuse"]and not r["legacy"]))
            cases.append(row);bucket.setdefault((a,f,p),[]).append(row)
        for (a,f,p),g in bucket.items():
            assert len(g)==(24 if f=="study"else 12)and [v["j"]for v in g]==list(range(len(g)))
            done=[v["complete"]for v in g]
            table.append(dict(seed=i,arm=a,family=f,panel=p,n=len(g),
              **{k:sum(r[k]for r in g)for k in SCORES},
              opposed=sum(x*y for x,y in zip(done[::2],done[1::2],strict=True)),
              quads=sum(all(done[j:j+4])for j in range(0,len(g),4))))
        def result(a,p):return [r["complete"]for r in bucket[a,"study",p]]
        def goal(a,p):return [v["complete"]for v in bucket[a,"previous",p]]
        for a in ALL:
            needed=[result(a,p)for p in ("direct","early","late","reword","other","check")]
            new,first,last,again,cross,practice=needed
            pairs=sum(x*y for x,y in zip(new[::2],new[1::2],strict=True))
            quads=sum(all(new[j:j+4])for j in range(0,len(new),4))
            flip=[x*y for x,y in zip(first,last,strict=True)]
            both=sum(x*y for x,y in zip(flip[::2],flip[1::2],strict=True))
            earlier=sum(sum(goal(a,p))for p in ("direct","select","recast"))
            gain=[]
            for left,n in ((OLD,6),("mixed",8)):
                for name in ("direct","early","late","reword","other","check"):
                    diff=changed(bucket[left,"study",name],bucket[a,"study",name],"complete")
                    contrasts.append(dict(seed=i,control=left,arm=a,panel=name,**diff))
                    if name=="direct":gain.append(diff["after"]>=diff["before"]+n and diff["spoils"]<=2)
            direct=int(sum(new)>=16 and pairs>=7 and quads>=3 and all(gain))
            contrast=int(min(sum(first),sum(last))>=12 and sum(flip)>=8 and both>=4)
            transfer=int(sum(again)>=12 and sum(cross[::2])>=6 and sum(cross[1::2])>=4 and earlier>=12)
            old=scope[i,a]["passed"]
            gates.append(dict(seed=i,arm=a,practice=sum(practice),direct=sum(new),pairs=pairs,quads=quads,
                early=sum(first),late=sum(last),common=sum(flip),opposite=both,paraphrase=sum(again),
                known=sum(cross[::2]),held=sum(cross[1::2]),earlier=earlier,
                adequate=direct,contrast=contrast,transfer=transfer,retained=old,
                passed=int(all((old,direct,contrast,transfer)))))
    return dict(marks=scores,judgments=cases,reading=table,gains=contrasts,gate=gates)


if __name__=="__main__":
    assert RATINGS
    data=grade()
    for k,g in data.items():
        for j in range(0,len(g),432):output(f"playroom_{k}_{j//432+1:03d}.csv",g[j:j+432])
        assert g==list(rows(k,"playroom"))
    for v in data["gate"]:print("PLAYROOM",v)
