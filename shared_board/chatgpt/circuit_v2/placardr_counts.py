"""PLACARDR. Rebuild all contrasts and audit every baseline, including negative screens."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from placard_counts import FIELDS,rows,buckets,changed
from placardr_cases import c,base,EXTRA,PANELS,MODES,ask,pin,verify as deck

TABLES=("runs","items")
VALUES=tuple(k for k in FIELDS if k not in ("raw","past"))
FIXED=("prompt","before","anchor","after","final","direct","read","opening","demo","opened","late")
OLD=tuple(q for k in c.FRESH for q in ("same_"+k,"later_"+k))
ADD=tuple(q for k in EXTRA for q in ("same_"+k,"later_"+k))


def fit(group,keys):
    pairs=[(x,y)for k in keys for x,y in zip(group["same_"+k],group["later_"+k],strict=True)]
    return dict(same=sum(x["internal"]for x,y in pairs),later=sum(y["internal"]for x,y in pairs),
        shared=sum(x["internal"]*y["internal"]for x,y in pairs),
        joint=sum(x["internal"]*y["internal"]*y["swap"]for x,y in pairs),
        visits=sum(x["whole"]*y["whole"]*y["swap"]for x,y in pairs))


def total(runs,items):
    previous={r["seed"]:r for r in rows("runs","placard")if r["arm"]=="full_range"}
    baseline={(r["seed"],r["panel"],r["j"]):r for r in rows("items","placard")if r["arm"]=="full_range"}
    prior={r["seed"]:r for r in rows("overview","placard")if r["arm"]=="full_range"}
    entries=buckets(items,"seed")
    digest=deck()
    assert runs and len(runs)==len(entries)==len({r["seed"]for r in runs})
    summary=[];diff=[];gate=[];overview=[]
    for run in runs:
        i=run["seed"];k=previous[i]
        group=entries[i,]
        assert pin(group)==run["items"]and run["deck"]==digest
        assert run["reference"]==k["exam"]and run["model"]==k["model"]and run["parent"]==k["parent"]
        panels=buckets(group,"mode","panel")
        assert len(panels)==len(MODES)*len(PANELS)
        first=prior[i]
        ref={}
        for m in MODES:
            stats={};data={};losses=0
            hdr=dict(seed=i,mode=m)
            for p in PANELS:
                g=panels[m,p];control=panels["boost",p];data[p]=g
                assert [v["j"]for v in g]==list(range(48,96))
                for x,y in zip(g,control,strict=True):
                    assert all(x[k]==y[k]for k in FIXED)
                    assert x["prompt"]==pin(ask(base.deck()[x["j"]],p))
                    if p in c.PANELS and m=="boost":
                        snap=baseline[i,p,x["j"]]
                        assert all(x[k]==snap[k]for k in ("answer","prompt","direct","used","read","before","anchor","after",*VALUES))
                    assert all(x[k]in (0,1)for k in VALUES)and 0<=x["used"]<=1000000
                    if m=="past":assert not x["used"]
                    if m=="only":assert x["used"]==1000000
                    if m=="plain":assert x["used"]==x["direct"]
                    assert x["internal"]==x["tool"]*x["actor"]*x["site"]
                    assert x["whole"]==int((1-x["opened"]if p=="original_quiet"else x["internal"])
                       and x["later"]and not(x["opening"]or x["demo"]or x["late"]))
                stats[p]=dict(**hdr,panel=p,n=len(g),**{k:sum(v[k]for v in g)for k in VALUES},
                    opposed=sum(g[j]["internal"]*g[j+2]["internal"]for j in range(48)if j%4<2),
                    groups=sum(all(x["internal"]for x in g[j:j+4])for j in range(0,48,4)),
                    bank=sum(v["internal"]*v["swap"]for v in g),
                    **{k:round(sum(v[k]for v in g)/48)for k in ("direct","used","read")})
                summary.append(stats[p])
                for k in ("internal","whole","swap","later"):
                    d=changed(control,g,k)
                    diff.append(dict(**hdr,panel=p,key=k,**d))
                    if (k=="later"or(k=="internal"and p!="original_quiet"))and p in c.PANELS:
                        losses=max(losses,d["spoils"])
            for key,forms in (("previous",c.FRESH),("additional",EXTRA)):
                obj=fit(data,forms)
                overview.append(dict(**hdr,deck=key,**obj))
                if m=="boost":
                    ref[key]=obj
                    if key=="previous":assert obj["joint"]==first["matching"]and obj["visits"]==first["complete"]
            a=stats["old"]["internal"];s=stats["original_split"]["internal"]
            low=min(stats[p]["internal"]for p in (*OLD,*ADD))
            four=min(stats[p]["groups"]for p in (*OLD,*ADD))
            gain=obj["joint"]-ref["additional"]["joint"]
            useful=int(gain>=20 or ref["additional"]["joint"]>=172)
            read=int(useful and min(a,s)>=46 and low>=40 and four>=8 and losses<=2 and m not in ("only","past"))
            quiet=int(first["regress"]==first["unwanted"]==first["quiet"]==0)
            gate.append(dict(**hdr,act=a,split=s,reword=stats["original_reword"]["internal"],
                low=low,groups=four,loss=losses,gain=gain,read=read,regress=first["regress"],
                unwanted=first["unwanted"],quiet=quiet,passed=int(read and quiet)))
    return dict(summary=summary,changes=diff,overview=overview,gate=gate)


def verify():
    d=total(*(list(rows(k,"placardr"))for k in TABLES))
    for k,g in d.items():assert list(rows(k,"placardr"))==g,k
    for v in d["gate"]:print("PLACARDR",v)


if __name__=="__main__":verify()
