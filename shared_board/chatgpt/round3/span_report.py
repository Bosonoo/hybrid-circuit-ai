"""R3ROLER. Read raw answers without instantiating a trained model."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from span_world import scene,make,proof,SALTS,N,STYLES,LESSONS,donor
from span_cell import ARMS,TAGS,OUT,CODE,load
from lex_cell import correct
from canvas_report import write


def grade(rec,w,lesson,salt):
    t=donor(w,lesson,salt)
    desired=w.targets[t,6:9]
    need=w.permanent[t,0].bool()
    assert need.sum()*2==len(t)
    response=torch.tensor(rec["response"])
    assert response.shape==(len(t),3,12)
    assert response[:,:,1].min()>=0 and response[:,:,1].max()<=8
    good=correct(response,desired)
    change=torch.tensor(rec["change"]).bool()
    success=good.all(1)&change.eq(need)
    pct=lambda value:100.*value.double().mean().item()
    values=dict(proposed=pct(good[:,0]),later=pct(good[:,1]),unaffected=pct(good[:,2]),
                launched=pct(torch.tensor(rec["launched"])),complete=pct(success),
                unwanted=pct(change[~need]),missed=pct(~change[need]),
                quartet=pct(success.reshape(-1,4).all(1)))
    passed=(values["complete"]>=90 and values["quartet"]>=80 and
            max(values["unwanted"],values["missed"])<=5)
    return dict(**values,passed=int(passed))


def report():
    root=OUT/CODE
    rows=[]
    changes=[]
    cases={s:scene(s,"short",N) for s in SALTS}
    proofs={(s,u):proof(make(d,u,s)) for s,d in cases.items() for u in LESSONS}
    same={}
    for tag in TAGS:
        doc=load(root/(tag+"_test.json"))
        assert doc["tag"]==tag and doc["parent"]==load(OUT/"R3LEXR"/(tag+"_fit.json"))["models"]["all"]
        fixed=(doc["practice"],doc["context"])
        assert same.setdefault(tag[-1],fixed)==fixed
        assert len(doc["rows"])==len(proofs)
        keys={(r["salt"],r["lesson"]) for r in doc["rows"]}
        assert keys==set(proofs)
        for r in doc["rows"]:
            s,u=r["salt"],r["lesson"]
            d=cases[s]
            assert r["base"]==d.proof() and r["deck"]==proofs[s,u]
            assert set(r["arms"])==set(ARMS)
            assert all(set(q)==set(STYLES) for q in r["arms"].values())
            for k in STYLES:
                meta=dict(seed=int(tag[-1]),style=k,lesson=u,salt=s)
                stats={a:grade(rec[k],d.w,u,s) for a,rec in r["arms"].items()}
                for a,out in stats.items():
                    rows.append(dict(model=tag[0]+a,**meta,**out))
                delta={a:stats["consume"]["complete"]-stats[a]["complete"] for a in ARMS if a!="consume"}
                changes.append(dict(model=tag[0],**meta,**delta))
        print(tag,doc["counts"],doc["coefficients"],flush=True)
    write(root/"per_panel.csv",rows)
    write(root/"differences.csv",changes)


if __name__=="__main__":
    torch.set_num_threads(1)
    report()
