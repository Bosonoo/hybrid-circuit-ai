"""DEEDBOOK. Rebuild the paired comparisons from aggregate counts and anonymous classes."""
import sys,re
from pathlib import Path
from collections import defaultdict,Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table


def grade(t):
    rows=defaultdict(dict)
    for q in t["stories"]:
        i,a,k=q["seed"],q["arm"],q["panel"]
        assert i in (1,2,3)and a in ("off","normal","pair","returning","reference","ordered","gru")
        assert k in ("earlier","paired")and q["case"]in range(8)
        assert q["case"]not in rows[i,a,k]
        rows[i,a,k][q["case"]]=q
        assert q["role"]==q["worker"]*(1-q["rival"])
        assert q["used"]==q["object"]*(1-q["other"])
        assert q["event"]==q["submitted"]*q["structure"]*q["role"]*q["used"]*q["effect"]*q["action"]
        assert q["strict"]==q["event"]*q["ordered"]*q["first"]
        assert 0<=q["hits"]<=q["lines"]and 0<=q["matched"]<=q["grams"]
        assert 0<=q["later"]<=max(0,q["lines"]-1)and q["hits"]-q["later"]in (0,1)
        assert 0<=q["post"]<=int(bool(q["person"]))
        if a in ("off","normal"):assert q["hidden"]==q["bypass"]==-1
        assert re.fullmatch("[0-9a-f]{64}",q["story"])and re.fullmatch("[0-9a-f]{64}",q["receipt"])
    fits=set()
    for run in t["runs"]:
        i,a=tag=run["seed"],run["arm"]
        assert tag not in fits
        fits.add(tag)
        assert all(re.fullmatch("[0-9a-f]{64}",run[k])for k in ("replay","exam","deck","library"))
        pair=rows[i,a,"paired"]
        first=rows[i,a,"earlier"]
        assert len(first)==len(pair)==8
        for j in range(4):
            x,y=pair[2*j],pair[2*j+1]
            t["twins"].append(dict(seed=i,arm=a,j=j,same=int(bool(x["words"])and x["story"]==y["story"]),
                same_name=int(bool(x["person"])and x["person"]==y["person"]),
                **{k:int(x[k]and y[k])for k in ("job","role","used","action","event","strict","post","final")}))
        allrows=list(first.values())+list(pair.values())
        for k,b in (("earlier",list(first.values())),("paired",list(pair.values())),("total",allrows)):
            stats={f:sum(z[f]for z in b)for f in
                ("job","submitted","structure","worker","rival","role","used","action","effect","event","strict",
                 "post","final","own","requested","lines","hits","later","exact","grams","matched","words")}
            names=Counter(z["person"]for z in b if z["person"]and z["credible"])
            jobs=sum(z["job"]and z["role"]for z in b)
            loss=stats["job"]-jobs
            own=sum(z["own"]and not z["event"]for z in b)
            drawing=sum(z["own"]and not z["requested"]for z in b)
            ext={}
            for cond in ("bypass","hidden"):
                if a in ("off","normal"):found=fix=spoil=-1
                else:
                    found=sum(z[cond]for z in b)
                    fix=sum(z["post"]>z[cond]for z in b)
                    spoil=sum(z["post"]<z[cond]for z in b)
                    assert found+fix-spoil==stats["post"]
                ext.update({cond:found,cond+"_fix":fix,cond+"_spoil":spoil})
            t["panels"].append(dict(seed=i,arm=a,panel=k,count=len(b),**stats,**ext,
                names=len(names),constant=max(names.values(),default=0),written=sum(z["credible"]for z in b),
                ends=len({z["ending"]for z in b if z["ending"]}),
                kept=jobs,lost=loss,job_event=sum(z["job"]*z["event"]for z in b),
                own_bad=own,wrong_draw=drawing,
                later_total=sum(max(z["lines"]-1,0)for z in b),
                role_loss=int(stats["job"]>0 and 2*loss>=stats["job"]),
                draw_gap=int(2*own>=len(b))))
    assert 16*len(fits)==len(t["stories"])
    for i,a in fits:
        if a!="pair":continue
        before=rows[i,"off","earlier"]
        assert before
    for i in (1,2,3):
        for a,parent in (("pair","off"),("returning","normal")):
            if (i,a)not in fits:continue
            for k in ("earlier","paired"):
                p=rows[i,parent,k]
                after=rows[i,a,k]
                for f in ("job","role","used","event","strict","own","requested","post","final"):
                    delta=[after[j][f]-p[j][f]for j in range(8)]
                    t["changes"].append(dict(seed=i,arm=a,parent=parent,panel=k,outcome=f,
                        gain=delta.count(1),loss=delta.count(-1),net=sum(delta)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for f in ("runs","stories"):t[f]=list(table("deedbook",f))
    for src in ("homeport","shipyard"):
        tag=lambda v:(v["seed"],v["arm"],v["panel"],v["case"])
        parent={tag(q):q for q in table(src,"visits")}
        full={tag(q):q for q in table(src,"logs")}
        for q in t["stories"]:
            if (q["arm"]in ("off","normal"))!=(src=="homeport"):continue
            a,b=parent[tag(q)],full[tag(q)]
            assert all(a[f]==q[f]for f in ("job","submitted","credible","event","own","requested","post","final"))
            assert all(b[f]==q[f]for f in ("story","receipt","role","structure","words"))
    grade(t)
    for f in ("panels","twins","changes"):assert t[f]==list(table("deedbook",f))
    print("DEEDBOOK",len(t["runs"]),len(t["stories"]),len(t["twins"]))


if __name__=="__main__":check()
