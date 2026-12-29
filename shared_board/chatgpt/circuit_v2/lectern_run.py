"""LECTERN. Run each command separately and verify the observations against VOCATIVE."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lectern_fit as train
from lectern_fit import folder,tap,ALL as ARMS
import vocative_run as reference
import lectern_signals as signals
from vocative_run import (read,save,torch,sha,setup,pin,observed,fingerprint,
                          STATES,EXTRA,extract,basis,old,decks,identity,src,decision,
                          order,panelnames,questions)


def code():
    return dict(fit=pin(train.code()),input=sha(Path(signals.__file__)),probe=sha(Path(__file__)),baseline=pin(reference.code()))


def compared(data,parent):
    for k,ref in parent.items():
        if k.split("_")[0]in train.TAPS:assert data[k]==ref


def state(arm,step):
    assert arm in ARMS and step in STATES
    return arm+"_"+str(step)


def practice(i,material,models,rev):
    values={}
    for k in order(range(128),rev):
        index=old.group(i,k)[0]
        for w in order(range(2),rev):
            lines=index[w]
            seen,y=material[2*k+w]
            assert [v for q,v in lines]==y.tolist()
            choice={a:decision.choice(models[a],observed(seen,tap(a.split("_")[0])))for a in order(models,rev)}
            for j in range(8):
                for halt in (0,1):
                    whom=(k+w+j)%2
                    site=4*j+2+halt
                    assert lines[site][1]==halt
                    values[8*k+j,whom,halt]=(lines[site][0],{a:x[site]for a,x in choice.items()})
    result=[]
    for j,r in enumerate(old.manifest(i)["practice"]):
        pair=[values[j,e,v]for e in range(2)for v in range(2)]
        assert r["messages"]==pin([s for s,_ in pair])
        result.append({a:[z[a]for _,z in pair]for a in models})
    return result


def project(h,i):
    d=reference.folder(h,i)
    seal=read(d/"teaching.json")
    assert seal["cfg"]==train.source.origin(h,i)
    models={}
    for a in ARMS:
        stages,_=train.load(h,i,a,seal)
        for k in STATES:models[state(a,k)]=stages[k]
    return models


def describe(i,models):
    assert pin(decks.manifest())==EXTRA
    mark={k:fingerprint(m.state_dict())for k,m in models.items()}
    return dict(code=code(),seed=i,practice=pin(old.manifest(i)),extra=EXTRA,
                models=mark,engine=str(torch.__version__))


def sample(batches,ref,models,key,rev):
    results={}
    for j in order(range(4),rev):
        obs=observed(batches[j],"middle")
        results[j]={k:decision.choice(models[k],obs)for k in order(models,rev)
                    if key[-1]<0 or k.endswith("_4096")}
    return dict(**{k:ref[k]for k in ("lines","n","padded","signals")},
                outputs={k:[results[j][k]for j in range(4)]for k in results[0]})


def receipt(d,cfg,index,phase):
    path=d/f"{phase}_t{index}.json"
    assert path.resolve()==path
    x=read(path)
    assert x["cfg"]==pin(cfg)and x["index"]==index and x["stamp"]==pin(x["data"])
    key=panelnames()[index]
    assert x["data"]["lines"]==pin(questions(key))
    assert set(x["data"]["outputs"])=={k for k in cfg["models"]if key[-1]<0 or k.endswith("_4096")}
    return x


def validated(h,i,models):
    d=folder(h,i)
    cfg=describe(i,models)
    base,_,earlier=reference.validated(h,i,reference.project(h,i))
    x,y=[read(d/(m+".json"))for m in ("exam","repeat")]
    assert x["cfg"]==y["cfg"]==cfg and x["proof"]==y["proof"]
    assert x["stamp"]==y["stamp"]==pin(x["proof"])
    assert cfg["practice"]==base["cfg"]["practice"]
    assert x["proof"]["cache"]==pin(read(signals.folder(h,i)/"check.json"))
    # Same training control and all readouts from the same saved evaluation tensors.
    import seesaw_run as original
    old,_,records=original.validated(h,i,original.project(h,i))
    def compare_free(p,q):
        for k in p:
            if k.startswith("middlefree_"):
                assert p[k]==q[k.replace("middlefree_","middlecov_")]
    for p,q in zip(x["proof"]["practice"],old["proof"]["practice"],strict=True):compare_free(p,q)
    for index,r in enumerate(records):
        compare_free(receipt(d,cfg,index,"exam")["data"]["outputs"],r[0]["outputs"])
    for v,w in zip(x["proof"]["practice"],base["proof"]["practice"],strict=True):compared(v,w)
    parts=[]
    for index in range(len(panelnames())):
        a,b=[receipt(d,cfg,index,m)for m in ("exam","repeat")]
        assert a["data"]==b["data"]and x["proof"]["parts"][index]==a["stamp"]
        prior=earlier[index][0]
        for k in ("lines","signals","n","padded"):assert prior[k]==a["data"][k]
        compared(a["data"]["outputs"],prior["outputs"])
        parts.append((a["data"],a["seconds"],b["seconds"]))
    return x,y,parts


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("exam","repeat")
    t=time.monotonic()
    d=folder(h,i)
    rev=phase=="repeat"
    models=project(h,i)
    cfg=describe(i,models)
    material,record=train.source.readout(h,i)
    prior=practice(i,material,models,rev)
    del material
    if rev:assert prior==read(d/"exam.json")["proof"]["practice"]
    prior_ref=read(reference.folder(h,i)/"exam.json")
    assert prior_ref["cfg"]["code"]==reference.code()
    origin,earlier=signals.parent(h,i)
    scratch=signals.folder(h,i)
    stamp=read(scratch/"check.json")
    assert origin==stamp["cfg"]and stamp["n"]==144
    parts={}
    start=time.monotonic()
    keys=panelnames()
    assert len(keys)==144 and len(set(keys))==144
    stamps={}
    times={}
    for index in order(range(len(keys)),rev):
        key=keys[index]
        family=key[1]if key[-1]<0 else key[0]
        times.setdefault(family,time.monotonic())
        train.budget(h,i,times[family])
        path=d/f"{phase}_t{index}.json"
        assert path.resolve()==path
        t0=time.monotonic()
        batch,meta=signals.checked(scratch,index,origin,earlier[index])
        parts[index]=meta
        if not path.exists():
            data=sample(batch,earlier[index],models,key,rev)
            if rev:assert data==receipt(d,cfg,index,"exam")["data"]
            save(path,dict(cfg=pin(cfg),index=index,data=data,stamp=pin(data),seconds=time.monotonic()-t0))
        part=receipt(d,cfg,index,phase)
        if rev:assert part["data"]==receipt(d,cfg,index,"exam")["data"]
        check=reference.receipt(reference.folder(h,i),prior_ref["cfg"],index,"exam")
        for k in ("lines","signals","n","padded"):assert check["data"][k]==part["data"][k]
        compared(part["data"]["outputs"],check["data"]["outputs"])
        stamps[index]=part["stamp"]
        train.budget(h,i,times[family])
        if len(stamps)%6==0 or len(stamps)==1:
            print("LECTERN",i,phase,len(stamps),family,round(time.monotonic()-start,1),flush=True)
    assert pin([parts[j]for j in range(len(keys))])==stamp["files"]and describe(i,models)==cfg
    proof=dict(cache=pin(stamp),parts=[stamps[j]for j in range(len(keys))],practice=prior)
    dest=d/(phase+".json")
    if not dest.exists():save(dest,dict(cfg=cfg,proof=proof,stamp=pin(proof),seconds=time.monotonic()-t))
    assert read(dest)["proof"]==proof
    if rev:validated(h,i,models)


if __name__=="__main__":
    setup()
    for k in sys.argv[3:]:run(Path(sys.argv[1]),int(k),sys.argv[2])
