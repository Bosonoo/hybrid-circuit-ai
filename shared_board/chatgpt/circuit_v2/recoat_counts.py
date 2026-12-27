"""RECOAT. Validate the crossing and score all interventions on the published outputs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import frontporch_counts as ref
from recoat_cases import deck,WRITERS,pin,history,ORDER,PANELS,STYLES
from loom_counts import rows,buckets
from guestbook_counts import OLDER,NEGATIVE
from jacket_counts import PARTS
STUDY="recoat"


def contrast(i,after,before,x,y,field):
    assert len(x)==len(y)
    up=sum(a>b for a,b in zip(x,y))
    down=sum(a<b for a,b in zip(x,y))
    assert sum(x)-sum(y)==up-down
    return dict(seed=i,arm=after,control=before,kind=field,n=len(x),total=sum(x),prior=sum(y),gain=up-down,up=up,down=down)


def marks(group):
    trials=buckets(group,"style","j")
    assert len(trials)==96
    visits=[]
    for style in STYLES:
        for j in range(48):
            seq=trials[style,j]
            r=history(j,style)
            assert [q["name"]for q in seq]==list(ORDER[r["panel"]])
            for k,x in enumerate(seq):
                assert x["message"]==pin(r["lines"][k])and x["t"]==k
                assert x["ok"]==int(x["right"]and not x["blocked"])
                assert x["excess"]==int(x["name"]in ref.QUIET and not x["empty"])
                assert x["fresh"]==j//2%2
            visits.append(int(all(x["ok"]for x in seq)))
    def short(f):
        return [x["ok"]for x in group if x["name"]in ("holder","place")and f==x["fresh"]]
    def take(k):return [x["ok"]for x in group if x["name"]==k]
    results=dict(known=short(0),new=short(1),story=take("story"),chat=take("chat"),pick=take("pick"),
                 remember=take("holder"),where=take("place"),visit=visits,
                 pairs=[u*v for u,v in zip(visits[::2],visits[1::2])],
                 blocked=[x["blocked"]for x in group],excess=[x["excess"]for x in group])
    assert all(len(results[k])==96 for k in ("known","new","visit","remember","where","pick"))
    assert len(results["story"])==len(results["chat"])==24
    return results


def total(runs,items,controls):
    main=buckets(items,"seed","arm")
    codes=buckets(runs,"seed","arm")
    old=buckets(controls,"seed","arm")
    reference={v["seed"]:v for v in rows("runs","jacket")if v["arm"]=="w101"}
    earlier=buckets([v for v in rows("answers","playhouse")if v["arm"]=="linked"],"seed")
    assert len(main)==len(codes)==len(old)==len(runs)and len({q["scripts"]for q in runs})==1
    gates=[]
    gains=[]
    summary=[]
    checks=[]
    styles=[]
    prior=[]
    for i in sorted({q["seed"]for q in runs}):
        scores={}
        safety={}
        pair={}
        anchor=reference[i]
        for a in WRITERS:
            r,=codes[i,a]
            group=main[i,a]
            protected=old[i,a]
            assert pin(group)==r["answers"]and pin(protected)==r["control"]and r["n"]==52631190
            assert r["model"]==anchor[dict(w101="model",w000="old",w111="new")[a]]
            assert pin(deck())==r["deck"]and r["parent"]==anchor["parent"]
            assert [u["j"]for u in protected]==list(range(48))
            for k,label in enumerate(PARTS,1):
                assert r[label]==anchor[label+"_"+a[k]]
            if a=="w111":
                for u,v in zip(protected,earlier[i,],strict=True):
                    assert all(u[k]==val for k,val in v.items()if k!="arm")
            else:
                parent=old[i,"w111"]
                for k in (*OLDER,*NEGATIVE):
                    check=contrast(i,a,"w111",[q[k]for q in protected],[q[k]for q in parent],k)if k in OLDER else dict(seed=i,arm=a,control="w111",kind=k,n=48,total=sum(q[k]for q in protected),prior=sum(q[k]for q in parent))
                    if k in NEGATIVE:
                        check["down"]=sum(max(0,u[k]-v[k])for u,v in zip(protected,parent))
                        check["up"]=sum(max(0,v[k]-u[k])for u,v in zip(protected,parent))
                        check["gain"]=check["prior"]-check["total"]
                    checks.append(check)
            prior.append(dict(seed=i,arm=a,**{k:sum(u[k]for u in protected)for k in (*OLDER,*NEGATIVE)}))
            mark=scores[a]=marks(group)
            public=main[i,"w111"]
            assert all(z["message"]==t["message"]for z,t in zip(public,group,strict=True))
            same=sum(z["spelling"]==t["spelling"]for z,t in zip(public,group))
            summary.append(dict(seed=i,arm=a,**{k:sum(v)for k,v in mark.items()},same=same))
            fresh=sum((u[k]&~v[k]).bit_count()for u,v in zip(protected,old[i,"w111"])for k in ("restricted","utterance"))
            current=sum(max(0,u[k]-v[k])for u,v in zip(group,public)for k in ("blocked","excess"))
            safety[a]=(fresh,current)
            for h,name in enumerate(STYLES):
                v=mark["visit"][48*h:48*(h+1)]
                pair[a,name]=sum(b*c for b,c in zip(v[::2],v[1::2]))
                subset=[q for q in group if q["style"]==name]
                def ok(*names,f=None):return sum(q["ok"]for q in subset if q["name"]in names and (f is None or q["fresh"]==f))
                styles.append(dict(seed=i,arm=a,style=name,n=48,pick=ok("pick"),visit=sum(v),
                    new=ok("holder","place",f=1),known=ok("holder","place",f=0),who=ok("holder"),
                    place=ok("place"),story=ok("story"),pairs=pair[a,name],excess=sum(q["excess"]for q in subset),
                    block=sum(q["blocked"]for q in subset)))
        for control in ("w111","w000"):
            for k,x in scores["w101"].items():
                if k not in ("blocked","excess"):gains.append(contrast(i,"w101",control,x,scores[control][k],k))
        dif={v["kind"]:v for v in gains if v["seed"]==i and v["control"]=="w111"}
        retention=max(q["down"]for q in checks if q["seed"]==i and q["arm"]=="w101"and q["kind"]in OLDER)
        prior_bad=max(q["down"]for q in checks if q["seed"]==i and q["arm"]=="w101"and q["kind"]in NEGATIVE)
        retained=int(retention<=2 and not prior_bad)
        earlier_bad,new_bad=safety["w101"]
        pair_min=min(pair["w101",d]for d in STYLES)
        unknown=dif["new"]
        known=dif["known"]
        story=dif["story"]
        advantage=story["total"]-sum(scores["w000"]["story"])
        visit=dif["visit"]
        safe=not(earlier_bad or new_bad)
        help_=unknown["gain"]>=12 and known["down"]<=2 and story["down"]<=2 and visit["gain"]>=4
        exact=unknown["total"]>=80 and pair_min>=6
        gates.append(dict(seed=i,new=unknown["total"],gain=unknown["gain"],known=known["down"],
              spoiled=story["down"],advantage=advantage,gain_visit=visit["gain"],worst_pairs=pair_min,
              lost=retention,earlier_bad=earlier_bad,new_bad=new_bad,safe=int(safe),retained=retained,
              repairs=int(help_),absolute=int(exact),qualified=int(help_ and exact and safe and retained and advantage>0)))
    return dict(summary=summary,gains=gains,gate=gates,retention=checks,styles=styles,skills=prior)


def check():
    tables=total(*(list(rows(k,STUDY))for k in ("runs","items","older")))
    for k,v in tables.items():assert v==list(rows(k,STUDY)),k
    for b in tables["gate"]:print("RECOAT",b)
    return tables


if __name__=="__main__":check()
