"""Do the recorded roof paths look different before and after pixel quantisation?"""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import report
import house_school as ref


@lru_cache(None)
def roofs():
    return np.stack([ref.refs((k,0,0))[1] for k in range(4)])


def distances(points,anchor):
    # The grader uses Euclidean distances in both directions. Reducing
    # squared distances first saves work without changing the definition.
    v=points[None,:,None,:]-(roofs()+anchor)[:,None,:,:]
    d=v[...,0]**2+v[...,1]**2
    a=np.sqrt(d.min(1)).mean(1)
    b=np.sqrt(d.min(2)).mean(1)
    return .5*(a+b)


def margin(cost,goal):
    opponent=[i for i in range(4) if i!=goal]
    rival=min(opponent,key=lambda i:cost[i])
    return float(cost[rival]-cost[goal]),rival


def raster(trace):
    u=np.arange(13,dtype=np.float32)[None,:,None]/12.
    path=np.asarray(trace,dtype=np.float32)
    if len(path)==1:
        return np.rint(path).astype(int)
    flat=np.rint(path[:-1,None]+u*(path[1:,None]-path[:-1,None])).astype(int)
    indices=np.unique(flat[:,:,0]+128*flat[:,:,1])
    return np.stack((indices%128,indices//128),1)


def contour(xy):
    # Drop zero-length intervals, including the onset and release dwell.
    use=np.r_[True,(np.diff(xy,axis=0)!=0.).any(1)]
    curve=xy[use]
    assert len(curve)>=2
    return ref.arc(curve,np.linspace(0.,1.,257))


def measure(r,e,goal):
    assert r["id"]==e["id"]
    i=r["ink"]
    h=i["strokes"][1]
    a,b=i["down"][1],i["up"][1]
    trace=np.asarray(e["xy"][a:b],dtype=float)
    assert len(trace)==b-a and min(e["levels"][a:b])>0
    stamp=np.asarray(e["path"][1])
    raw=np.stack((stamp%128,stamp//128),1)
    anchor=np.asarray(i["anchor"])
    original=distances(raw,anchor)
    rest=list(h["alternate"])
    rest.insert(goal,h["chamfer"])
    assert len(raw)==h["pixels"]
    assert np.allclose(rest,original,rtol=0.,atol=1.e-10)
    score,rival=margin(original,goal)
    assert (score>0.)==h["closer"]
    actual=contour(trace)
    smooth,against=margin(distances(actual,anchor),goal)
    # A translated trajectory is only a counterfactual test of the
    # effect of rounding. The circuit has already issued the actions.
    values=[]
    for dx in range(4):
        for dy in range(4):
            shift=np.array([dx,dy])*.25
            ink=raster(trace+shift)
            if dx==dy==0:
                same=np.array_equal(ink,raw)
                disagreement=len(set(128*ink[:,1]+ink[:,0])^set(stamp))
            values.append(margin(distances(ink,anchor+shift),goal)[0])
    intended=roofs()[goal]+anchor
    centre=(actual-intended).mean(0)
    return dict(id=e["id"],arm=r["arm"],first=r["first"],goal=goal,actual=score,alternative=rival,
             confirmed=score>0.,continuous=smooth,rival=against,smooth=smooth>0.,
             moved=int(np.sum(np.array(values)>0)),switches=(min(values)<=0.<max(values)),
             low=min(values),high=max(values),rounded=values[0],same=same,pixel_delta=disagreement,
             dx=float(centre[0]),dy=float(centre[1]))


def count(traces):
    groups=defaultdict(list)
    for r in traces:
        groups[(r["seed"],r["arm"],r["confirmed"])].append(r)
    for (s,a,won),items in sorted(groups.items()):
        masks=sum(r["same"] for r in items)
        yield dict(seed=s,arm=a,correct=won,n=len(items),same_pixels=masks,
             max_differing=max(x["pixel_delta"] for x in items),
             continuous=sum(x["smooth"] for x in items),sensitive=sum(x["switches"] for x in items),
             shifted_correct=sum(x["moved"] for x in items),shifted_total=len(items)*16,
             avg_dx=float(np.mean([x["dx"] for x in items])),avg_dy=float(np.mean([x["dy"] for x in items])),
             avg_actual=float(np.mean([x["actual"] for x in items])),
             avg_continuous=float(np.mean([x["continuous"] for x in items])))


def emit():
    output=[]
    for q in sorted(report.DATA.glob("v2atlasgreet?p??join/join_*.json")):
        run=Path(q.parent.name)
        s=report.read(run/"settings.json")
        z=report.read(run/q.name)
        for e in z["examples"]:
            r=z["rows"][e["id"]]
            if e["arm"] not in ("change","original") or not r["ink"]["strokes"][1]["complete"]:
                continue
            task=s["layouts"][r["layout"]]
            output.append(dict(seed=s["seed"],panel=s["panel"],history=s["panel"]*8+r["layout"],
                     **measure(r,e,task["parts"][0])))
    if output:
        report.output("pitch.csv",output)
        report.output("pitch_summary.csv",list(count(output)))


if __name__=="__main__":
    emit()
