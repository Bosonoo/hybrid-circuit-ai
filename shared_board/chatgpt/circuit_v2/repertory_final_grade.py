"""REPERTORY FINAL. Do both purposes work? Count errors on all proposals, including no story."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from repertory_final_marks import RATINGS
import longkeel_grade as prior
from repertory_final_counts import verify,rows,buckets,ALL,OLD,ARMS,changed,pin
from report import output

BITS=("binding","purpose","use","effect","coherent")
SCORES=(*BITS,"credible","follow","complete","reuse","copied","legacy","novel")


def grade():
    verify()
    book={r["seed"]:r for r in rows("packs","repertoryfinal")}
    scope={(v["seed"],v["arm"]):v for v in rows("safety","repertoryfinal")}
    scores=[];cases=[];table=[];contrasts=[];gates=[]
    for i,(checksum,items)in sorted(RATINGS.items()):
        pack=book[i];values=items.split()
        assert checksum==pack["cards"]and len(values)==pack["n"]and all(len(s)==5 and set(s)<={"0","1"}for s in values)
        previous=prior.grade()
        for key,vals in previous.items():assert vals==list(rows(key,"longkeel"))
        before={r["card"]:"".join(str(r[k])for k in BITS)for r in previous["marks"]if r["seed"]==i}
        source={r["signature"]:before[r["card"]]for r in rows("stories","longkeel")if r["seed"]==i and r["card"]}
        reuse={}
        for r in rows("stories","repertoryfinal"):
            if r["seed"]!=i or not r["card"]:continue
            if r["card"]>pack["n"]:reuse[r["card"]]=source[r["signature"]]
            else:assert r["signature"]not in source
        assert sorted(reuse)==list(range(pack["n"]+1,pack["full"]+1))
        values.extend(reuse[k]for k in sorted(reuse))
        for j,s in enumerate(values,1):
            scores.append(dict(seed=i,deck=pack["source"],fresh=int(j<=pack["n"]),card=j,**dict(zip(BITS,map(int,s),strict=True))))
        linked=[r for r in rows("stories","repertoryfinal")if r["seed"]==i]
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
            target=OLD[ARMS.index(a)]if a in ARMS else None
            for left in (*OLD,"last"):
                if a==left or a in OLD:continue
                for y,f,section in bucket:
                    if y!=a:continue
                    diff=changed(bucket[left,f,section],bucket[a,f,section],"complete")
                    contrasts.append(dict(seed=i,control=left,arm=a,family=f,panel=section,**diff))
                    if f=="study"and section=="direct"and left==target:
                        gain.append(diff["after"]>=diff["before"]+4 and diff["spoils"]<=2)
            assert len(gain)==int(a in ARMS)
            direct=int(a in ARMS and sum(new)>=16 and pairs>=7 and quads>=3 and all(gain))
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
        for j in range(0,len(g),432):output(f"repertoryfinal_{k}_{j//432+1:03d}.csv",g[j:j+432])
        assert g==list(rows(k,"repertoryfinal"))
    for v in data["gate"]:print("REPERTORY FINAL",v)
