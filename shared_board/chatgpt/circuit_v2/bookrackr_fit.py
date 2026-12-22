"""BOOKRACKR. Fit on synthetic source labels, then freeze. Real drafts never enter training."""
from pathlib import Path
import argparse
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookrackr_cases as t
import bookrackr_cell as cell
import verso_run as original
from inset_cell import sheets,ascii_light
from verso_run import read,store,signature,digest,PARENTS,source,N

CODE=tuple(dict.fromkeys(("bookrack_cases","bookrack_cell","bookrackr_fit","bookrackr_cell","bookrackr_cases","bookendr_cell",
                        "verso_run","inset_cell","inset_body","turnpage_cell",*source.FILES)))


def folder(h,a,i):
    return h/("v2bookrackrfit"+a+str(i))


def settings(h,a,i,get=read):
    p=original.folder(h,a,i,"open")
    assert get(p/"settings.json")==original.config(h,a,i,"open",get)
    assert get(p/"restart.json")["source"]==digest(p/"result.json")
    return dict(actor=a,seed=i,protocol=t.lock(),ridge=t.RIDGE,decay=t.DECAY,
            per_arm=3*cell.WIDTH,practice=len(t.practice()),reader=digest(p/"restart.json"),
            torch=str(torch.__version__),numpy=np.__version__,
            files={key:digest(Path(__file__).with_name(key+".py")) for key in CODE})


def rows(pins,words):
    raw=[pins.encode(ascii_light(s)) for s in words]
    return cell.pieces(sheets(raw))


def status(pins,weights,exam):
    records=[]
    for kind,j,r,first,second in exam.outside():
        batch=rows(pins,[first,second])
        if kind=="matched":
            assert np.array_equal(*cell.cues(batch,False)[:,:4096])
        for key in t.FITS:
            actions,v=cell.policy(batch,weights,key)
            records.append(dict(kind=kind,j=j,role=r,version=key,first=actions[0],second=actions[1],
               first_ok=int(actions[0]==t.DRAFT),second_ok=int(actions[1]==t.NOTE),
               pair=int(actions==[t.DRAFT,t.NOTE]),signals=signature(v.tolist())))
    for z,query in enumerate(exam.IDLE):
        batch=rows(pins,[query])
        for key in t.FITS:
            actions,v=cell.policy(batch,weights,key)
            records.append(dict(kind="idle",j=z,role="quiet",version=key,first=actions[0],second=-1,
               first_ok=int(actions[0]==t.WAIT),second_ok=0,pair=0,signals=signature(v.tolist())))
    return records


def counts(checks):
    out={}
    for key in t.FITS:
        u={}
        for group in ("matched","plain","idle"):
            y=[r for r in checks if r["kind"]==group and r["version"]==key]
            u[group]=sum(r["first_ok"] if group=="idle" else r["pair"] for r in y)
        out[key]=u
    return out


def reference(p,setup,get=read):
    cfg=get(p/"settings.json")
    assert setup==cfg
    data=get(p/"result.json")
    assert data["setup"]==digest(p/"settings.json") and data["weights"]==digest(p/"w.npz")
    assert data['total']==counts(data['checks']) and data['new']==counts(data['extra'])
    return data


def load(p,setup,get=read):
    data=reference(p,setup,get)
    with np.load(p/"w.npz",allow_pickle=False) as weights:
        assert sorted(weights.files)==sorted(t.FITS)
        out={k:weights[k] for k in t.FITS}
        assert all(cell.WIDTH==v.shape[0] and 3==v.shape[1] for v in out.values())
    return out,data


def proof(p,result):
    return dict(source=digest(p/"result.json"),check=signature([result["checks"],result["extra"]]),total=result["total"],new=result["new"])


@torch.inference_mode()
def run(h,a,i,restart):
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    cfg=settings(h,a,i)
    if not restart and not (p/"settings.json").exists():
        store(p/"settings.json",cfg)
    assert read(p/"settings.json")==cfg
    writer,_,_=original.models(h,a,i,"open")["real"]
    material=t.practice()
    features=rows(writer.pins,[s for s,_ in material])
    labels=[u for _,u in material]
    if restart:
        w,_=load(p,cfg)
    else:
        w=cell.fit(features,labels,i)
        if not (p/"w.npz").exists():
            with (p/"w.npz").open("xb") as f:
                np.savez_compressed(f,**w)
        with np.load(p/"w.npz",allow_pickle=False) as saved:
            assert all(np.array_equal(saved[k],v) for k,v in w.items())
    marks={}
    for key in t.FITS:
        choice,y=cell.policy(features,w,key)
        expected=cell.cues(features,key!="uniform") @ w[key]
        assert abs(y-expected).max()<1.e-9
        marks[key]=sum(z==y for z,y in zip(choice,labels,strict=True))
    result=status(writer.pins,w,t.old)
    extra=status(writer.pins,w,t)
    rec=dict(setup=digest(p/"settings.json"),weights=digest(p/"w.npz"),
        codes=signature(features),practice=marks,checks=result,total=counts(result),extra=extra,new=counts(extra))
    if not restart and not (p/"result.json").exists():
        store(p/"result.json",rec)
    assert rec==reference(p,cfg)
    if restart:
        v=proof(p,rec)
        if not (p/"restart.json").exists():
            store(p/"restart.json",v)
        assert read(p/"restart.json")==v
    print(a,i,restart,marks,rec["total"],rec["new"],flush=True)


def args():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    return vars(cli.parse_args())


if __name__=="__main__":
    run(**args())
