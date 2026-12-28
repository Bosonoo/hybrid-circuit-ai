"""BACKSTAY. Mechanical component changes and two matched ordering controls."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from brocade_cases import pin
from loom_counts import rows,buckets
from backstay_plan import CROSS,MASK,index,PART
NAMES=("layers","rivet","rolling","request","pen")
FIELDS=("opposite","origin_triple","intrusion","partial","mentions_next","mentions_prior","facts","need","use","effect","finish","strict","later","whole","note","five",
        "continued","raw_end","via_end","other_short","empty","internal","ready","bad","raw")


def comparisons(runs,items):
    groups=buckets(items,"seed","panel","arm")
    older={(v["seed"],v["panel"],v["arm"],v["j"]):v for v in rows("items","halyard")}
    assert len(groups)==2*len(CROSS)*len(runs)>0
    totals=[];pairs=[];effect=[];observed=[];rotations=[];placed=[]
    for r in runs:
        i=r["seed"]
        assert r["items"]==pin([v for v in items if v["seed"]==i])
        for p in ("four","scatter"):
            tag=dict(seed=i,panel=p)
            bag={a:groups[i,p,a]for a in CROSS}
            for name,w in zip(NAMES,(15360,6145,6176,418,258),strict=True):
                v=[x[name]for x in bag["remote"]]
                assert len(v)==48 and min(v)>=0 and max(v)<=w
                observed.append(dict(**tag,source=name,width=w,n=len(v),changed=sum(u>0 for u in v),
                                     total=sum(v),largest=max(v)))
            summary={}
            for a,z in bag.items():
                assert [u["j"]for u in z]==list(range(48,96))
                for v in z:
                    j=v["j"]
                    source=older[i,p,"remote",j]
                    assert v["mask"]==CROSS[a]
                    assert v["lexical"]==source["lexical"]
                    assert all(v[k]==source[k]for k in ("prompt","account","internal","ready","same"))
                    other=bag["remote"][j-48]
                    assert all(v[k]==other[k]for k in (*NAMES,"hidden"))
                    if a in ("writer","remote"):
                        endpoint=older[i,p,a,j]
                        assert all(v[k]==endpoint[k]for k in ("response","attempt","post","state","need","effect"))
                    assert index(a,j)==v["foreign"]
                    if a in ("remote","layers"):
                        old=older[i,p,a,j]
                        assert all(v[k]==old[k]for k in ("response","attempt","post","state","need","whole","effect","note"))
                    if v["same"]and a in MASK:
                        assert sum(v[k]for k in NAMES)==0
                        assert all(v[k]==source[k]for k in ("response","attempt","post"))
                score=dict(**tag,arm=a,n=len(z),**{k:sum(v[k]for v in z)for k in FIELDS},
                    quartets=sum(all(v["whole"]for v in z[j:j+4])for j in range(0,48,4)),
                    same=sum(v["same"]for v in z))
                totals.append(score);summary[a]=score
            for a,omit in PART.items():
                hit={}
                for b,c in (("remote",a),(omit,"layers")):
                    items0=list(zip(bag[b],bag[c],strict=True))
                    counts=dict(**tag,part=a,before=b,after=c,
                            same=sum(u["response"]==v["response"]for u,v in items0),
                            post=sum(u["post"]==v["post"]for u,v in items0),
                            before_equal=sum(u["received"]==v["received"]for u,v in items0))
                    for k in ("need","note","later","whole","bad","effect","raw"):
                        up=sum(u[k]<v[k]for u,v in items0)
                        down=sum(u[k]>v[k]for u,v in items0)
                        counts[k+"_up"]=up;counts[k+"_down"]=down
                    pairs.append(counts)
                    if b=="remote":hit=counts
                def difference(b,c,k):
                    return (summary[c][k]-summary[b][k])*(-1 if k=="note"else 1)
                stable=max(hit["whole_down"],hit["later_down"])<=2 and not hit["bad_up"]and not hit["raw_up"]
                for k in ("need","note"):
                    total=difference("remote","layers",k)
                    alone=difference("remote",a,k)
                    cost=difference(omit,"layers",k)
                    size=total>=8 and alone>=8 and 5*alone>=3*total and cost>=6
                    effect.append(dict(**tag,part=a,metric=k,total=total,alone=alone,cut=cost,
                           visits=hit["whole_down"],later=hit["later_down"],stable=int(stable),
                           carries=int(size and stable)))
            # Count the transfer from each unrelated state and the corresponding
            # control. Count actual matching triples for each neighbour everywhere.
            generic=[];specific=[]
            for a in ("opposite","next","prior"):
                for b in (("remote","layers")if a=="opposite"else("remote","layers","remote_"+a)):
                    items0=list(zip(bag[b],bag[a],strict=True))
                    extra="opposite"if a=="opposite"else"mentions_"+a
                    d={}
                    for k in ("need","note","later","whole","facts","opposite","effect","bad","raw","use",extra):
                        d[k+"_up"]=sum(u[k]<v[k]for u,v in items0)
                        d[k+"_down"]=sum(u[k]>v[k]for u,v in items0)
                    demand=d["need_up"]-d["need_down"]
                    total=d["whole_up"]-d["whole_down"]
                    style=d["note_down"]-d["note_up"]
                    new=d[extra+"_up"]
                    if a!="opposite":
                        if b=="layers":specific.append(demand<=-6 and total<=-6)
                        else:generic.append(demand>=6 and style>=8 and max(new,d["later_down"])<=2)
                    pairs0=dict(**tag,arm=a,control=b,delta=demand,visits=total,style=style,added=new,
                        unchanged=sum(u["response"]==v["response"]for u,v in items0))
                    # Only fields common to every control comparison enter this file.
                    rotations.append(dict(**pairs0,**{k:v for k,v in d.items()if not k.startswith("mentions_")}))
            assert len(generic)==4 and len(specific)==2
            placed.append(dict(**tag,generic=int(all(generic)),specific=int(all(specific)),
                        helpful=sum(generic),particular=sum(specific)))
    return dict(summary=totals,changes=pairs,contribution=effect,components=observed,
                substitutions=rotations,controls=placed)


def verify():
    out=comparisons(list(rows("runs","backstay")),list(rows("items","backstay")))
    for k,v in out.items():assert v==list(rows(k,"backstay")),k
    for v in out["contribution"]:
        if v["metric"]=="need":print("BACKSTAY",*v.values())
    for v in out["controls"]:print("BACKSTAY donor",*v.values())


if __name__=="__main__":verify()
