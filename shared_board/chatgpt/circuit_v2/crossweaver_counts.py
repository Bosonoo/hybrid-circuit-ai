"""Direct ordered trajectory comparisons with paired failure accounting."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crossweave_counts as earlier
from crossweave_counts import buckets,rows,c,cw,PINS
STUDY={"focus":"bobbin","mixed":"patchwork","linked":"canticle"}
MEASURES=("holder","place","note","story","return","cancel","facts","write","whole","speech","except_aside")


def delta(a,b,k):
    v=list(zip(a,b,strict=True))
    assert len(v)==48 and all(x["j"]==y["j"]and x["real"]==y["real"]and x["order"]==y["order"] for x,y in v)
    more=sum(x[k]<y[k]for x,y in v)
    less=sum(x[k]>y[k]for x,y in v)
    return dict(previous=sum(x[k]for x in a),now=sum(y[k]for y in b),repairs=more,spoiled=less,net=more-less)


def compare(runs,visits):
    original=buckets((r for r in rows("visits","crossweave")if r["arm"]=="coupled"),"seed","panel","mode")
    raw=buckets(visits,"seed","arm","panel","mode")
    assert runs and len(visits)==len(runs)*192 and len(raw)==len(runs)*4
    results=earlier.tally(visits)
    effects=[]
    leads=[]
    for fit in runs:
        i,a=fit["seed"],fit["arm"]
        assert fit["resumes"]==16 and fit["deck"]==PINS[i-1]==c.pin(cw.deck(i))
        prior,=[z for z in rows("runs",STUDY[a]) if z["arm"]==a and z["seed"]==i]
        assert fit["model"]==prior["model"]and fit["source"]==prior["exam"]
    for (i,a,p,m),v in sorted(raw.items()):
        baseline=original[i,p,m]
        label=dict(seed=i,arm=a,panel=p,mode=m)
        counters={k:delta(baseline,v,k)for k in MEASURES}
        for k,stats in counters.items():effects.append(dict(**label,key=k,**stats))
        if m=="interrupted":
            safe=all(sum(z[k]for z in v)<=sum(z[k]for z in baseline)for k in ("raw","applied"))
            diff={k:counters[k]["net"]for k in ("facts","story","whole")}
            rises=diff["story"]>=12 and diff["whole"]>=12
            ok=rises and diff["facts"]>=-2 and safe
            leads.append(dict(**label,**diff,retained=int(safe),lead=int(ok)))
    return dict(**results,changes=effects,leads=leads)


def verify():
    visits=list(rows("visits","crossweaver"))
    runs=list(rows("runs","crossweaver"))
    for k,v in compare(runs,visits).items():assert v==list(rows(k,"crossweaver")),k
    print("CROSSWEAVER",len(runs),"fits",len(visits),"visits",
          sum(r["passed"]for r in rows("gates","crossweaver")),"passing panels")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    verify()
