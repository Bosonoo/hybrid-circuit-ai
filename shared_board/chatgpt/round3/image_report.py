"""R3ZOOMR. Recreate resized displays and measure complete histories."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from image_world import N,SALTS,STYLES,panels as panels_make,case
from image_cell import TAGS,ARMS,OUT,LOOKS,COAST,CODE,load,BYTES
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
    sizes=[]
    for j,item in enumerate(row["steps"]):
        screen=screens[j]
        assert item["screen"]==screen.proof() and set(item["arms"])==set(ARMS)
        sizes.append(screen.sides[index,truth[:,3*j+1,1]])
        targets.append(screen.centres[index,truth[:,3*j+1,1]])
    sides=torch.stack(sizes,1)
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
        origins=get("starts")
        assert ((path-origins).abs()<=2).all() and ((origins>=7)&(origins<=122)).all()
        on_first=(origins[:,:,0]==positions).all(-1)
        aim=path[index[:,None],torch.arange(3)[None],values.argmax(-1)]
        where=(path==positions[:,:,None]).all(-1)
        choice=(aim==positions).all(-1)
        assert (get("aim")[peak>0]==aim[peak>0]).all()
        serial=get("match")[index[:,None],torch.arange(3)[None],values.argmax(-1)]
        ok=serial.bool()&(peak>0)
        size=get("sides")
        guesses=get("guesses")
        assert size.shape==guesses.shape==path.shape[:-1] and torch.isfinite(get("fit")).all()
        if a!="inverse":
            idx=get("fit").long()
            assert idx.min()>=0 and idx.max()<(5 if a=="one" else 10)
            assert torch.equal(size,11+2*(idx%5))
            if "floors" in row:
                verify=values>0 if a in ("any","allow") else values>=torch.tensor(row["floors"])[idx]
                assert torch.equal(verify,get("match").bool())
        permit=ok&said[:,1::3]
        assert torch.equal(permit,get("permit").bool())
        held=get("last")==0
        moved=get("moved")>0
        assert not (moved&~permit).any()
        good=((positions-end).norm(dim=-1)<1.)&held&permit
        change=((donor-end).norm(dim=-1)<1.)&held&permit
        final=speech&good.all(1)
        stats[a]=dict(initial_size=pct(guesses[:,:,0]==sides),first_size=pct(size[:,:,0]==sides),
              joint=pct(where[:,:,0]&size[:,:,0].eq(sides)),coarse=pct(on_first),first=pct(where[:,:,0]),any=pct(where.any(-1)),choice=pct(choice),
              permitted=pct(permit),motion=pct(moved),land=pct(good),all_three=pct(good.all(1)),
              opposite=pct(change[different]),wanted=pct(good[different]),
              reports=pct(said),names=pct(name),drawing=pct(drawn),replies=pct(language),
              graph=pct(changed),spoken=pct(speech),complete=pct(final),
              quartet=pct(final.view(-1,4).all(1)),
              quiet=pct(~moved),one=pct(good[:,0]),two=pct(good[:,1]),back=pct(good[:,2]))
    return stats


def report():
    root=OUT/CODE
    panels=[]
    decisions=[]
    cases={(s,k):case(s,k,N) for s in SALTS for k in STYLES}
    records={tag:load(root/(tag+"_test.json")) for tag in TAGS}
    for tag,f in records.items():
        fit=load(OUT/"R3GUIDER"/(tag+"_fit.json"))
        calibration=load(root/(tag+"_fit.json"))
        assert calibration["parent"]==fit["fits"]["pairs"]["model"]
        assert f["model"]==calibration["model"] and len(calibration["floors"])==10
        for row in f["rows"]:
            row["floors"]=calibration["floors"]
        assert f["tag"]==tag and f["n"]==N and f["looks"]==LOOKS and f["coast"]==COAST
        assert len(f["rows"])==len(cases)
    for j,((s,k),d) in enumerate(cases.items()):
        views=[panels_make(d.w,s,i,k) for i in range(3)]
        for tag,f in records.items():
            row=f["rows"][j]
            assert row["salt"]==s and row["style"]==k and row["world"]==d.proof()
            assert row["bytes"]==BYTES
            for turn in row["steps"]:
                for p,q in (("forward","any"),("missing","allow")):
                    a,b=turn["arms"][p],turn["arms"][q]
                    for x in ("starts","looks","sides","guesses","fit","values"):
                        assert a[x]==b[x]
            results=grade(row,d,views)
            info=dict(seed=int(tag[-1]),salt=s,style=k)
            for a,v in results.items():
                panels.append(dict(model=tag[0]+a,**info,**v))
            main=results["forward"]
            loss=main["wanted"]-results["exchange"]["wanted"]
            safe=results["missing"]["quiet"]
            passed=main["spoken"]>=85 and main["land"]>=90 and main["complete"]>=80 and loss>=60
            delta=lambda a,field:main[field]-results[a][field]
            decisions.append(dict(model=tag[0],**info,loss=loss,safe=safe,passed=int(passed),
                 accepted=int(passed and safe>=95),filters=delta("one","land"),
                 forward=delta("inverse","land"),price=delta("any","land"),
                 protect=safe-results["allow"]["quiet"]))
        print(s,k,"verified")
    write(root/"per_panel.csv",panels)
    write(root/"decisions.csv",decisions)


if __name__=="__main__":
    torch.set_num_threads(1)
    report()
