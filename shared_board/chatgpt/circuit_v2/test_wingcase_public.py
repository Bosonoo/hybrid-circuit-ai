"""WINGCASE. Reconstruct signed gaps, first loss and recovery from public tables."""
from collections import defaultdict,Counter
from pathlib import Path
import csv,sys,re,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

EPS=1.e-6
TOL=1.e-5
FIELDS="before decay incoming after held deposits overlap err seen".split()


def tag(q):return q["seed"],q["kind"],q["panel"]


def compare(t):
    tabledir=Path(__file__).resolve().parent/"metrics"
    with (tabledir/"signpostr_panels.csv").open(encoding="utf8",newline="")as g:
        originals={(int(q["seed"]),q["kind"],q["deck"]):q for q in csv.DictReader(g)
                   if q["arm"]=="contrast"and q["panel"]=="crowd"}
    groups=defaultdict(list)
    for r in t["steps"]:groups[(*tag(r),r["j"])].append(r)
    checks={}
    for r in t["visits"]:
        k=(*tag(r),r["j"])
        assert k not in checks
        checks[k]=r
    done=set()
    for run in t["runs"]:
        k=tag(run)
        assert k not in done
        done.add(k)
        origin=originals[k]
        for key in ("weights","hand","source","trace","evidence","exam","replay","script"):
            assert re.fullmatch("[a-f0-9]{64}",run[key])
        assert all(origin[s]==run[s]for s in ("source","trace","evidence"))
        assert float(run["residual"])<TOL
        output=Counter()
        pairs=[]
        named=dict(zip(("seed","kind","panel"),k))
        for j in range(256):
            key=(*k,j)
            z=groups.pop(key)
            v=checks.pop(key)
            assert [a["lesson"]for a in z]==list(range(5))
            xs=[{f:float(a[f])for f in FIELDS}for a in z]
            before=0.
            for index,a in enumerate(xs):
                assert all(math.isfinite(x)for x in a.values())
                assert 0<=a["overlap"]<=1+1.e-8 and 0<=a["err"]<=TOL and a["seen"]in (0.,1.)
                assert abs(a["before"]-before)<TOL
                assert abs(a["decay"]+a["incoming"]+a["before"]-a["after"])<TOL
                assert abs(a["held"]+a["deposits"]-a["after"])<TOL
                if not a["seen"]:assert a["before"]==a["after"]and not(a["decay"]or a["incoming"])
                if index==0:assert abs(a["after"]-a["held"])<TOL and not a["deposits"]
                before=a["after"]
            hits=[a["after"]>EPS for a in xs]
            first=next((m for m in range(1,5)if hits[m-1]and not hits[m]),0)
            recovery=any(x and not y for y,x in zip(hits,hits[1:]))
            won=bool(hits[0])
            lost=won and not hits[-1]
            recovered=won and hits[-1] and first>0
            survived=xs[-1]["held"]>EPS
            move=bool(v["valid"]and v["hit_a"]and v["hit_b"])
            for b in ("a","b"):
                assert v["hit_"+b]<=v["valid_"+b]
                gap=float(v["gap_"+b])
                assert abs(gap-xs[-1]["after"])<TOL
                if abs(gap)>EPS:assert bool(v["choose_"+b])==(gap>0)
            pairs.append(move)
            ix=range(1,5)
            high=max(ix,key=lambda m:xs[m]["overlap"])
            low=min(ix,key=lambda m:xs[m]["overlap"])
            diff=lambda m:xs[m]["before"]-xs[m]["after"]
            usable=xs[high]["overlap"]>xs[low]["overlap"]
            decline=diff(high)>diff(low)
            flip=xs[first]
            main=int(abs(flip["incoming"])>abs(flip["decay"]) and flip["incoming"]<0 and first>0)
            for name,val in dict(initial=won,final=hits[-1],unchanged=all(hits),failed=lost,
                 available=lost and survived,opposes=lost and xs[-1]["deposits"]<0,
                 recovered=recovered,early=not won,first=first>0 and won,deposit=main and won,
                 ties=abs(xs[-1]["after"])<=EPS,any_repair=recovery,valid=v["valid"],
                 wrong_click=hits[-1]and not move,both=move,
                 overlap=usable,larger=usable and decline).items():output[name]+=int(val)
            t["tracks"].append(dict(**named,j=j,first=first,repair=int(recovery),lost=int(lost),
                 present=int(survived),recovered=int(recovered),early=int(not won),late=int(hits[-1]),
                 click=int(move),high=high,low=low,comparable=int(usable),harm=int(usable and decline),
                 dominant=main))
        score=sum(a and b for a,b in zip(pairs[::2],pairs[1::2]))
        assert score==int(origin["complete"])==run["complete"]
        assert output["valid"]==int(origin["acquired"]) and output["both"]==int(origin["individuals"])
        assert output["first"]==output["failed"]+output["recovered"]
        t["summary"].append(dict(**named,**output,complete=score,
            retained=int(output["failed"]>=20 and output["available"]*4>=output["failed"]*3),
            similarity=int(output["overlap"]>0 and output["larger"]*5>=output["overlap"]*3)))
    assert not groups and not checks


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for n in ("runs","steps","visits"):t[n]=list(table("wingcase",n))
    compare(t)
    for n in ("tracks","summary"):assert t[n]==list(table("wingcase",n))
    print("WINGCASE",len(t["runs"]),len(t["steps"]),len(t["tracks"]))
    for q in t["summary"]:
        if q["panel"]=="new":print(q)


if __name__=="__main__":check()
