"""DRESSCIRCLE. Count exact submitted histories and masked independent observations separately."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dresscircle_marks import RATINGS
from loom_counts import buckets,rows
from playroom_trials import pin,play
ARMS=("last","full")
FAMILY={"last":"aligned","full":"twelve"}
PANELS=("direct","reword","other","cancel")
BITS=("binding","purpose","use","effect","coherent")


def total(packs,cases):
    base=list(rows("visits","repertory"))
    live=buckets(base,"seed","cycle")
    trials=buckets(cases,"seed","cycle")
    runs=buckets(rows("runs","repertory"),"seed","cycle")
    old={(r["seed"],r["arm"],r["panel"],r["j"]):r for r in rows("judgments","longkeel")if r["family"]=="study"}
    source={(r["seed"],r["arm"],r["panel"],r["j"]):r for r in rows("stories","longkeel")if r["family"]=="study"}
    assert len(trials)==len(packs)==len(RATINGS)>0
    aggregates=[];gates=[];ratings=[];repeats=[]
    observations={}
    for (i,a,p,j),prior in old.items():
        if a not in FAMILY.values():continue
        prior_card=source[i,a,p,j]["signature"]
        if prior_card!="none":
            slot=observations.setdefault((i,prior_card),[])
            slot.append((1,a,p,j,tuple(prior[k]for k in BITS)))
    for rec in sorted(packs,key=lambda q:(q["seed"],q["cycle"])):
        i,b=rec["seed"],rec["cycle"]
        links=trials[i,b]
        stamp,bits=RATINGS[i,b]
        values=[(0,)*5]+[tuple(map(int,v))for v in bits.split()]
        assert all(len(x)==5 and set(x)<={0,1}for x in values)
        assert len(values)==1+rec["n"]and stamp==rec["cards"]
        assert pin(links)==rec["cases"]and len(links)==192
        assert pin(live[i,b])==rec["source"]and pin(runs[i,b])==rec["runs"]
        origin={r["arm"]:r["exam"]for r in runs[i,b]}
        cards={}
        index={(r["arm"],r["panel"],r["j"]):r for r in live[i,b]}
        before={(r["arm"],r["panel"],r["j"]):r for r in live[i,1]}
        assert len(index)==len(before)==384
        scores={}
        for u in links:
            p,a,j,n=u["panel"],u["arm"],u["j"],u["card"]
            tag=dict(seed=i,cycle=b,arm=a,panel=p,j=j)
            w=index[a,p,j];c=before[a,p,j]
            prior=source[i,FAMILY[a],p,j]
            assert u["exam"]==origin[a]
            assert pin(play(p)[j])==w["prompt"]==c["prompt"]==prior["prompt"]
            assert (c["response"],c["eligible"])==(prior["response"],prior["eligible"])
            assert (a,p,j)not in scores and 0<=n<len(values)
            assert (n==0)==(u["signature"]=="none")
            assert cards.setdefault(n,u["signature"])==u["signature"]
            if p=="cancel":
                assert n==0
                keep=prior["eligible"];current=w["eligible"];meaning=0
            else:
                prev=old[i,FAMILY[a],p,j]
                keep=prev["complete"]
                meaning=int(all(values[n]))
                current=w["eligible"]*meaning
                if n:
                    link=observations.setdefault((i,u["signature"]),[])
                    for cycle,writer,group,idx,formerly in link:
                        if cycle==b:continue
                        repeats.append(dict(**tag,previous=cycle,writer=writer,group=group,idx=idx,digest=u["signature"],
                            changed=int(formerly!=values[n]),formerly=int(all(formerly)),now=meaning))
                    link.append((b,a,p,j,values[n]))
            quiet=w["quiet"]if p=="cancel"else 0
            twin=int(p=="direct"and current and index[a,"cancel",j]["eligible"])
            row=dict(**tag,card=n,**dict(zip(BITS,values[n],strict=True)),
                 eligible=w["eligible"],meaning=meaning,old=keep,complete=current,excess=w["excess"],
                 silent=quiet,together=twin,invalid=w["invalid"],new=int(current>keep),lost=int(current<keep),
                 problem=w["problem"],action=w["action"],result=w["result"],literal=w["literal"],
                 complete_literal=current*w["literal"],different=current*(1-w["literal"]),
                 phrased=w["delivered"],follow=w["follow"],same=int(c["response"]==w["response"]))
            scores[a,p,j]=row
            ratings.append(row)
        assert set(cards)==set(range(len(values)))and len(set(cards.values()))==len(values)
        for a in ARMS:
            totals={}
            for p in PANELS:
                g=[scores[a,p,j]for j in range(24)]
                sums={k:sum(r[k]for r in g)for k in list(g[0])[6:]}
                assert sums["new"]-sums["lost"]==sums["complete"]-sums["old"]
                x=[r["complete"]for r in g]
                summary=dict(seed=i,cycle=b,arm=a,panel=p,n=24,**sums,
                  pairs=sum(all(x[q:q+2])for q in range(0,24,2)),both=sum(all(x[q:q+4])for q in range(0,24,4)),
                  left=sum(x[::2]),right=sum(x[1::2]))
                aggregates.append(summary)
                totals[p]=summary
            active=totals["direct"];q=totals["cancel"]
            previous=sum(before[a,"cancel",j]["quiet"]for j in range(24))
            spoiled=sum(before[a,"cancel",j]["quiet"]>index[a,"cancel",j]["quiet"]for j in range(24))
            passes=int(active["complete"]>=active["old"]+6 and active["lost"]<=2 and
                       active["pairs"]>=4 and spoiled==0 and q["lost"]==0)
            gates.append(dict(seed=i,cycle=b,arm=a,original=active["old"],direct=active["complete"],
                    paired=active["pairs"],together=active["together"],silent=q["silent"],quiet_before=previous,
                    lost_silence=spoiled,novel=totals["other"]["right"],reword=totals["reword"]["complete"],
                    same_lesson=active["complete_literal"],signal=passes))
    return dict(items=ratings,summary=aggregates,screen=gates,repeated=repeats)


def verify():
    data=total(*(list(rows(k,"dresscircle"))for k in ("packs","cases")))
    for k,d in data.items():assert d==list(rows(k,"dresscircle")),k
    for r in data["screen"]:print("DRESSCIRCLE",*r.values())
    print("Paired readings",len(data["repeated"]),"different",sum(r["changed"]for r in data["repeated"]))


if __name__=="__main__":verify()
