"""VIEWGATE. Disentangle answer strength and its access to the question menu."""
import sys
from pathlib import Path
from collections import defaultdict
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from hesitate_fit import new,verify,assign,raw_weights,folder,sig,digest,parent as actor
from hesitate_run import settings,HOLD,SIZE,screen
from hesitate_scores import s,M

MODES=("actual","open","ungated","compare")


def interval_limit(rows):
    # On an exact threshold tie the pair receives zero.
    intervals=[(v["lower"],v["upper"]) for v in rows if v["lower"]<v["upper"]]
    points=sorted(set(q for z in intervals for q in z))
    scores=[sum(a<t<b for a,b in intervals) for t in
            [(x+y)/2 for x,y in zip(points,points[1:])]]
    return max(scores,default=0)


def entries(model,obs,trial):
    if not obs or not trial["eligible"]:
        return {}
    score=model.ready(torch.tensor([obs["provisional"]])*3.)[0,0]
    before=torch.tensor(obs["original"])
    now=torch.tensor(obs["route"])
    assert actor.choice(now)==obs["choice"]
    assert torch.equal(now[::2],before[::2]) and torch.allclose(now.sum(),before.sum())
    assert obs["direct"]["exact"]==trial["direct"]
    assert obs["offered"].get("exact",0)==trial["offered"]
    # Recreate the full intervention, keeping the total current to those
    # destinations intact. The estimate of the original mixture can be
    # unidentifiable at saturation. Do not silently set that case to zero.
    simple=before.clone()
    mass=before[1]+before[3]
    simple[1]=mass*score.sigmoid()
    simple[3]=mass*(-score).sigmoid()
    diff=simple-before
    key=int(diff.abs().argmax())
    gap=float(diff[key])
    use=-1.
    if abs(gap)>1e-5:
        use=float((now[key]-before[key])/gap)
        assert -.001<=use<=1.001
        assert float((before+use*diff-now).abs().max())<5e-6
    else:
        assert float((now-before).abs().max())<=1.1e-5
    target=1 if trial["direct"] else 3 if trial["offered"] else -1
    modes=dict(actual=obs["choice"],open=actor.choice(simple),
               ungated=int(simple.argmax()),compare=1 if score>0 else 3 if score<0 else -1)
    regular=int(target>0)
    hit={k:int(regular and v==target) for k,v in modes.items()}
    return dict(passable=regular,goal=target,readiness=float(score),mass=float(mass),
        reliability=float(score.sigmoid()),mixture=use,unchanged=int(torch.equal(now,before)),
        weak=int(float(simple.max())<actor.THRESHOLD),won_wait=int(int(simple.argmax())==2),
        won_write=int(int(simple.argmax())==0),repair=int(hit["open"]>hit["actual"]),
        damage=int(hit["open"]<hit["actual"]),**modes,
        **{"correct_"+k:z for k,z in hit.items()})


def comp(a,b):
    if not a or not b:
        return {**dict.fromkeys(MODES,0),**dict.fromkeys(
           ("observed","lower","upper","ordered","tie","repair","damage"),0)}
    both={k:int(a[k]==1 and b[k]==3) for k in MODES}
    lo,hi=b["readiness"],a["readiness"]
    return dict(**both,observed=1,lower=lo,upper=hi,ordered=int(lo<hi),tie=int(hi==lo),
           repair=int(both["open"]>both["actual"]),damage=int(both["open"]<both["actual"]))


def gather(t,tag,rows,pairs):
    actual=sum(x["actual"] for x in pairs)
    opened=sum(x["open"] for x in pairs)
    ordered=sum(x["ordered"] for x in pairs)
    repairs=sum(x.get("repair",0) for x in rows)
    damage=sum(x.get("damage",0) for x in rows)
    losses=sum(x["damage"] for x in pairs)
    access=int(opened>=actual+3 and losses<=1 and repairs>=2*damage)
    cap=interval_limit(pairs)
    n=len(pairs)
    calibrate=int(not access and n>0 and 5*ordered>=4*n and cap>=opened+3)
    out=dict(**tag,n=n,actual=actual,opened=opened,ordered=ordered,
        compare=sum(x["compare"] for x in pairs),ungated=sum(x["ungated"] for x in pairs),
        best=cap,repaired=sum(x["repair"] for x in pairs),spoiled=losses,
        identifiable=sum(x.get("mixture",-1)>=0 for x in rows),
        changed=sum(1-x.get("unchanged",1) for x in rows),passable=sum(x.get("passable",0) for x in rows),
        repaired_routes=repairs,lost_routes=damage,access=access,calibrate=calibrate,
        threshold=sum(x.get("weak",0) for x in rows),wait=sum(x.get("won_wait",0) for x in rows),
        write=sum(x.get("won_write",0) for x in rows),
        missed_ordered=sum(x["ordered"]*(1-x["actual"]) for x in pairs))
    assert cap>=out["compare"]
    return out


def fit(t,a,i,v):
    p=folder(M,a,i)
    src=p/"test"
    if not (src/"result.json").is_file():
        return
    result=s.fetch(src/"result.json")
    cfg=settings(p)
    assert result["setup"]==sig(cfg)
    assert cfg==s.fetch(src/"settings.json")
    record=verify(p/v,v,s.fetch(p/"settings.json"))
    model=new(i,v).eval()
    assign(p/v/"parameters.f32",model)
    assert raw_weights(model)==record["trained"]
    tag=dict(arm=a,seed=i,variant=v)
    all_rows=[]
    all_pairs=[]
    origin=sig([cfg,result["openings"]])
    for q in range(len(HOLD)):
        path=src/("q%02d.json"%q)
        assert digest(path)==result["questions"][str(q)]
        x=s.fetch(path)
        assert x["setup"]==sig([screen(q),origin])
        details=x["results"][v]
        matches=s.pairs(x["results"]["prior"]["queue"])
        assert matches==[(p["a"],p["b"]) for p in details["pairs"]]
        rows=[]
        pairs=[]
        keys=dict(**tag,question=q)
        for j in range(SIZE):
            val=entries(model,details["probes"][j],details["queue"][j])
            rows.append(val)
            t["cases"].append(dict(**keys,j=j,available=int(bool(val)),**val))
        for i0,j in matches:
            z=comp(rows[i0],rows[j])
            pairs.append(z)
            t["pairs"].append(dict(**keys,a=i0,b=j,**z))
        t["panels"].append(gather(t,keys,rows,pairs))
        all_rows+=rows
        all_pairs+=pairs
    stats=gather(t,tag,all_rows,all_pairs)
    forecast=int(stats["ordered"]>=14 and stats["n"]==17 and stats["opened"]-stats["actual"]<=2)
    t["decisions"].append(dict(**stats,forecast=forecast,source=digest(src/"result.json")))


@torch.no_grad()
def emit():
    t=defaultdict(list)
    for a in s.MODELS:
        for i in (1,2,3):
            for v in ("active","mixed"):
                fit(t,a,i,v)
    print("VIEWGATE",len(t["decisions"]),len(t["cases"]))
    for k,rows in t.items():
        for j in range(0,len(rows),1200):
            report.output("viewgate_"+k+"_%02d.csv"%(1+j//1200),rows[j:j+1200])


if __name__=="__main__":
    emit()
