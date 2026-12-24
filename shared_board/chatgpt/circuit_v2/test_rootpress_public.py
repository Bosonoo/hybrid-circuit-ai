"""ROOTPRESS. Recover first-order geometry from aggregate gradient products."""
from pathlib import Path
import math,sys,statistics
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table


def grade(rows,steps):
    i=steps[0]["seed"]
    assert i in (1,2,3)
    points=[z["base"]for z in steps]
    assert points[0]==1000 and points==sorted(set(points))and len(points)>=4
    assert points[-4:]==list(range(points[-1]-3000,points[-1]+1,1000))
    stats=[]
    def measure(r):
        aa,bb,cc,ab,ac,dd,ad,bd,cd,ee,ww=[float(r[k])for k in "aa bb cc ab ac dd ad bd cd ee ww".split()]
        assert min(aa,bb,cc,dd,ww)>0 and ee>=0 and abs(ab)<=math.sqrt(aa*bb)+1.e-10
        return dict(cos=ab/math.sqrt(aa*bb),ratio=ab/(3*aa),approx=math.sqrt(ee/cc),
                    rate=float(r["rate"]),actual=ac/(.75*aa),size=math.sqrt(dd/ww),
                    advance=ad/math.sqrt(dd*aa),previous=bd/math.sqrt(dd*bb),
                    both=cd/math.sqrt(dd*cc),new_norm=aa**.5,old_norm=bb**.5,norm=cc**.5)
    def block(items,tag):
        xs=list(map(measure,items))
        def mid(k):return statistics.median(v[k]for v in xs)
        return dict(seed=i,base=tag,n=len(items),neg=sum(q["cos"]<0 for q in xs),
                     strong=sum(q["cos"]<-.1 for q in xs),clipped=sum(v["norm"]>1 for v in xs),
                     backwards=sum(v["advance"]<0 for v in xs),**{k:mid(k)for k in xs[0]})
    assert len(rows)==12*len(steps)
    for head in steps:
        j=head["base"]
        z=[r for r in rows if r["base"]==j]
        assert len(z)==12==head["used"] and head["last"]==z[-1]["window"]
        assert [r["step"]for r in z]==list(range(j+1,j+13))
        assert all(r["verified"]==int(j!=points[-1]) and r["seed"]==i for r in z)
        stats.append(block(z,j))
    plate=block([r for r in rows if r["base"]in points[-4:-1]],0)
    stats.append(plate)
    return stats,dict(seed=i,step=points[-1],conflict=int(2*plate["strong"]>=plate["n"]),
                    harmful=int(plate["ratio"]<=-.1),
                    substantial=int(2*plate["strong"]>=plate["n"]and plate["ratio"]<=-.1),
                    slower=int(plate["size"]<stats[0]["size"]))


def check(t):
    stats=[]
    decisions=[]
    for s in t["fits"]:
        if not s["confirmed"]:continue
        select=lambda k:[r for r in t[k]if r["seed"]==s["seed"]]
        x,y=grade(select("rows"),select("starts"))
        stats+=x
        decisions.append(y)
    assert decisions==t["decisions"] and len(stats)==len(t["stats"])
    for x,y in zip(stats,t["stats"],strict=True):
        assert set(x)==set(y)and all(math.isclose(x[k],float(y[k]),rel_tol=1.e-10,abs_tol=1.e-12)for k in x)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t={k:list(table("rootpress",k))for k in ("fits","rows","starts","stats","decisions")}
    assert t["fits"]
    check(t)
    print("ROOTPRESS",len(t["rows"]),t["decisions"])
