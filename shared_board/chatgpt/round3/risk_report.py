"""R3SAMPLER. Verify every stop against its own prefix and examine outcomes."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from risk_cell import (ARMS,FITS,FORCE,CODE,LOOKS,STATE,OUT,TAGS,stop,load,
                       fingerprint,make_case,STYLES,SALTS,N,gallery)
from canvas_report import write
from find_report import score


def check(item,arm):
    r=item["arms"][arm]
    data=item["arms"]["future" if arm=="confidence" else arm]
    length=torch.tensor(r["steps"])
    assert length.shape==(N,) and length.min()>=1 and length.max()<=LOOKS
    if arm in FORCE:
        assert length.eq(FORCE[arm]).all()
    else:
        p,q=torch.tensor(data["prob"]),torch.tensor(data["delta"])
        assert p.shape==q.shape==(N,LOOKS)
        allowed=torch.stack([stop(p[:,t],q[:,t],t+1,arm) for t in range(LOOKS)],-1)
        assert (allowed.long().argmax(-1)+1==length).all()
    return dict(peaks=r["peaks"],arms={arm:r})


def report():
    root=OUT/CODE
    rows=[]
    deltas=[]
    records={tag:load(root/(tag+"_test.json")) for tag in TAGS}
    common={}
    for tag,doc in records.items():
        assert doc["tag"]==tag and len(doc["data"])==len(SALTS)
        assert doc["models"]["mean"]==load(OUT/"R3SAMPLE"/(tag+"_future_fit.json"))["model"]
        for arm in FITS:
            fit=load(root/(tag+"_"+arm+"_fit.json"))
            assert fit["tag"]==tag and fit["arm"]==arm
            assert common.setdefault(tag[-1],fit["practice"])==fit["practice"]
            assert doc["models"][arm]==fit["model"]
            assert common.setdefault(tag,fit["data"])==fit["data"]
            ref=load(OUT/"R3SAMPLE"/(tag+"_"+arm+"_fit.json"))
            for k in ("parent","practice","data","ordering","rows","updates","batch"):
                assert fit[k]==ref[k]
            if arm=="now":
                assert fit["model"]==ref["model"]
    for j,s in enumerate(SALTS):
        d,examples,film=make_case(s)
        digest=fingerprint((*examples[0],*examples[1],film))
        for k in STYLES:
            pages=[gallery(d.w,s,k,t) for t in range(3)]
            fingerprints=[p.proof() for p in pages]
            target=d.w.targets[:,7,1]
            counts=torch.stack([p.count[torch.arange(N),target] for p in pages],1)
            for tag,doc in records.items():
                row=doc["data"][j]
                assert row["salt"]==s and row["world"]==d.proof() and row["extra"]==digest
                assert row["bytes"]==STATE and len(row["trials"])==3*len(STYLES)
                trials=[q for q in row["trials"] if q["style"]==k]
                assert [q["page"] for q in trials]==fingerprints
                assert [q["turn"] for q in trials]==[0,1,2]
                assert all(set(q["arms"])==set(ARMS) for q in trials)
                chk=[z for q in trials for z in q["controls"]]
                agree=sum(int(z["same"]) for z in chk)
                assert len(chk)==9
                meta=dict(seed=int(tag[-1]),salt=s,style=k)
                result={}
                for a in ARMS:
                    seq=[check(t,a) for t in trials]
                    r=score(row,d.w,seq,pages,a)
                    steps=torch.tensor([v["arms"][a]["steps"] for v in seq]).T.double()
                    cost=float(steps.mean())
                    loss=sum(v["arms"][a]["forecast"] for v in seq)/3.
                    hit=int(r["passed"] and cost<=3.5 and (a!="future" or agree==9))
                    r.update(looks=cost,sites=529.*cost,loss=loss,
                         empty=float(steps[counts==0].mean()),unique=float(steps[counts==1].mean()),
                         duplicate=float(steps[counts==2].mean()),checked=agree if a=="future" else "",
                         accepted=hit)
                    result[a]=r
                    rows.append(dict(model=tag[0]+a,**meta,**r))
                main=result["future"]
                for a in ARMS[1:]:
                    ref=result[a]
                    deltas.append(dict(model=tag[0],**meta,other=a,complete=main["complete"]-ref["complete"],
                              saved=ref["looks"]-main["looks"],error="" if a=="mean" else ref["loss"]-main["loss"]))
            print(s,k,flush=True)
    write(root/"per_panel.csv",rows)
    write(root/"differences.csv",deltas)


if __name__=="__main__":
    torch.set_num_threads(1)
    report()
