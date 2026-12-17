"""Recreate physical displays and measure language, pointing and linking."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from guide_world import N,SALTS,STYLES,AT,panels as panels_make,scene
from guide_cell import TAGS,ARMS,OUT,LOOKS,COAST,FLOOR,CODE,load
from turn_core import REPORT
from canvas_report import write


def pct(t):
    return float(100*t.double().mean())


def grade(row,d,screens):
    n=len(d.w.targets)
    index=torch.arange(n)
    truth=d.w.targets
    answers=torch.tensor(row["words"])
    assert answers.shape==(n,9,12)
    flags=torch.tensor(row["changed"]).bool()
    actual=d.w.permanent[:,[0,1,0]].bool()
    changed=flags.eq(actual)
    assert (truth[:,:,0]==REPORT).all()
    name=answers[:,:,3:6].eq(truth[:,:,2:5]).all(-1)
    drawn=answers[:,:,6:].eq(truth[:,:,5:]).all(-1)
    said=answers[:,:,0].eq(REPORT)
    language=said&name&drawn
    speech=language.all(1)&changed.all(1)
    # The old three-card position is neither used nor credited.
    targets=[]
    for j,item in enumerate(row["steps"]):
        screen=screens[j]
        assert item["screen"]==screen.proof() and set(item["arms"])==set(ARMS)
        targets.append(screen.centres[index,truth[:,3*j+1,1]])
    positions=torch.stack(targets,1)
    assert positions.shape==(n,3,2)
    donor=positions[index^1]
    different=(positions!=donor).any(-1)
    assert different.sum()==2*n
    stats={}
    for a in ARMS:
        get=lambda key:torch.stack([torch.tensor(t["arms"][a][key]) for t in row["steps"]],1)
        path=get("looks")
        values=get("values")
        peak=get("peak")
        end=get("end")
        assert path.shape==(n,3,LOOKS,2) and torch.isfinite(values).all()
        assert torch.allclose(peak,values.amax(-1).clamp_min(0.),atol=1.e-6)
        assert ((path>=7)&(path<=119)&((path-7)%4==0)).all()
        aim=path[index[:,None],torch.arange(3)[None],values.argmax(-1)]
        where=(path==positions[:,:,None]).all(-1)
        choice=(aim==positions).all(-1)
        permit=(peak>=FLOOR)&said[:,1::3]
        held=get("last")==0
        moved=get("moved")>0
        assert not (moved&~permit).any()
        good=((positions-end).norm(dim=-1)<1.)&held&permit
        change=((donor-end).norm(dim=-1)<1.)&held&permit
        final=speech&good.all(1)
        stats[a]=dict(first=pct(where[:,:,0]),any=pct(where.any(-1)),choice=pct(choice),
              permitted=pct(permit),motion=pct(moved),land=pct(good),all_three=pct(good.all(1)),
              opposite=pct(change[different]),wanted=pct(good[different]),
              reports=pct(said),names=pct(name),drawing=pct(drawn),replies=pct(language),
              graph=pct(changed),spoken=pct(speech),complete=pct(final),
              quartet=pct(final.view(-1,4).all(1)),
              quiet=pct(~moved),one=pct(good[:,0]),two=pct(good[:,1]),back=pct(good[:,2]))
    return stats


def report():
    root=OUT/CODE
    data={}
    panels=[]
    decisions=[]
    for s in SALTS:
        for k in STYLES:
            d=scene(s,k,N)
            data[s,k]=d,[panels_make(d.w,s,j) for j in range(3)]
    for tag in TAGS:
        f=load(root/(tag+"_test.json"))
        fit=load(root/(tag+"_fit.json"))
        assert f["models"]==[fit["fits"][a]["model"] for a in ("predict","scramble")]
        assert f["tag"]==tag and f["n"]==N and f["looks"]==LOOKS and f["coast"]==COAST
        for r,(s,k) in zip(f["rows"],data,strict=True):
            d,views=data[s,k]
            assert r["salt"]==s and r["style"]==k and r["world"]==d.proof() and r["bytes"]==109896
            results=grade(r,d,views)
            info=dict(seed=int(tag[-1]),salt=s,style=k)
            for a,v in results.items():
                panels.append(dict(model=tag[0]+a,**info,**v))
            main=results["predict"]
            shift=results["exchange"]
            gap=main["first"]-max(results[x]["first"] for x in ("salient","scramble"))
            gap_pen=main["first"]-results["sketch"]["first"]
            loss=main["wanted"]-shift["wanted"]
            passed=main["spoken"]>=85 and main["land"]>=90 and main["complete"]>=80 and loss>=60
            decisions.append(dict(model=tag[0],**info,gap=gap,gap_pen=gap_pen,loss=loss,
                    donor=shift["opposite"],safe=results["missing"]["quiet"],passed=int(passed)))
        print(tag,"graded",flush=True)
    write(root/"per_panel.csv",panels)
    write(root/"decisions.csv",decisions)


if __name__=="__main__":
    torch.set_num_threads(1)
    report()
