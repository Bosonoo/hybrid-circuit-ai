"""PLAINREAD. Keep automatic, masked and cleanly delivered stories separate."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from plainread_marks import RATINGS
from switchplate_counts import rows,buckets,changed,pin
from report import output

ARMS=("original","observe","compose")
PANELS=("earlier","fresh","plain")
BITS=("cast","need","use","resolution","coherence")


def scores(i,d,n):
    digest,raw=RATINGS[i]
    assert d==digest
    seq=raw.split()
    assert len(seq)==n and all(len(v)==5 and not set(v)-set("01")for v in seq)
    return seq


def total(links):
    refs=list(rows("tools","midscene"))
    data={(x["seed"],x["arm"],x["panel"],x["j"],x["k"]):x for x in refs}
    assert len(data)==len(refs)
    against={(x["seed"],x["arm"],x["j"]):x for x in rows("matches","midscene")}
    rated=[];summary=[];compares=[]
    studies=buckets(links,"seed")
    assert set(studies)=={(i,)for i in RATINGS}and studies
    for (i,),batch in studies.items():
        assert len(batch)==120
        n=len({v["card"]for v in batch})
        assert {v["card"]for v in batch}==set(range(1,n+1))
        d=batch[0]["deck"]
        assert all(v["deck"]==d for v in batch)
        marks=scores(i,d,n)
        same={};mask={};seen=set()
        by=buckets(refs,"seed","arm","panel","j")
        book={}
        for v in batch:
            a,p,j,k,c=(v[s]for s in ("arm","panel","j","k","card"))
            assert (a,p,j)not in seen and a in ARMS and p in PANELS
            seen.add((a,p,j))
            r=data[i,a,p,j,k];ctrl=data[i,"original",p,j,k]
            assert v["source"]==pin(r)and r["story"]==1 and r["turn"]=="story"
            assert (r["question"],r["role"])==(ctrl["question"],ctrl["role"])
            assert same.setdefault(c,v["identity"])==v["identity"]
            assert mask.setdefault(v["identity"],c)==c
            raw=marks[c-1]
            hit=int(raw=="11111")
            if r["amount"]==0:assert raw=="00000"
            clean=int(r["ended"]and not r["bad"])
            seq=by[i,a,p,j]
            assert sum(x["story"]for x in seq)==1
            rest=int(all(x["correct"]and not x["bad"]for x in seq if not x["story"]))
            whole=rest*clean*hit
            cross=0
            if p=="plain":
                w=against[i,a,j]
                assert w["physical"]==int(all(x["correct"]for x in seq))
                cross=whole*w["one"]*w["other"]
            out=dict(seed=i,arm=a,panel=p,j=j,k=k,card=c,screen=r["correct"],
                     **dict(zip(BITS,map(int,raw),strict=True)),passed=hit,clean=clean,delivery=clean*hit,
                     visit=whole,cross=cross,missed=hit*(1-r["correct"]),
                     false=r["correct"]*(1-hit),game=int(r["game"]or r["effect"]))
            rated.append(out)
            book[a,p,j]=out
        order={p:sorted(j for a,q,j in seen if a=="original"and q==p)for p in PANELS}
        assert [len(order[p])for p in PANELS]==[4,12,24]
        for p in (*PANELS,"together"):
            plots=[(q,j)for q in PANELS if p in (q,"together")for j in order[q]]
            current={a:[book[a,q,j]for q,j in plots]for a in ARMS}
            for a,g in current.items():
                counts={key:sum(v[key]for v in g)for key in
                        ("screen",*BITS,"passed","clean","delivery","visit","cross","missed","false","game")}
                summary.append(dict(seed=i,arm=a,panel=p,n=len(g),cards=len({v["card"]for v in g}),**counts))
            for a,b in (("original","observe"),("original","compose"),("observe","compose")):
                for key in ("screen",*BITS,"passed","delivery","visit"):
                    compares.append(dict(seed=i,panel=p,left=a,right=b,measure=key,**changed(current[a],current[b],key)))
    return dict(items=rated,reading=summary,paired=compares)


def assemble(h):
    from plainread_mask import collect,folder
    import json
    links=[]
    for i in sorted(RATINGS):
        order,data=collect(h,i)
        path=folder(h)/f"cards{i}.jsonl"
        assert path.resolve()==path
        assert order==[json.loads(v)for v in path.read_text(encoding="ascii").splitlines()]
        d=pin(order)
        scores(i,d,len(order))
        for a,p,j,k,c,r in data:
            card=order[c-1]
            identity=pin({s:t for s,t in card.items()if s!="num"})
            links.append(dict(seed=i,arm=a,panel=p,j=j,k=k,card=c,identity=identity,source=pin(r),deck=d))
    for label,table in dict(mask=links,**total(links)).items():
        for j in range(0,len(table),384):
            output(f"plainread_{label}_{j//384+1:03d}.csv",table[j:j+384])


def verify():
    for label,data in total(list(rows("mask","plainread"))).items():
        assert data==list(rows(label,"plainread"))
        if label=="reading":
            for v in data:
                if v["panel"]in ("plain","together"):
                    print("PLAINREAD",*[v[s]for s in ("seed","arm","panel","n","screen","passed","false","missed","visit","cross")])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)==2:assemble(Path(sys.argv[1]))
    verify()
