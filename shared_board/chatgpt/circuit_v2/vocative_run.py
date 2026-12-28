"""Recreate each test message independently. No generated answer or desired intent enters the circuit."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import vocative_fit as train
from vocative_cell import (folder,read,save,torch,sha,setup,pin,ARMS,observed,fingerprint,
                           STATES,EXTRA,extract,basis,old,decks,identity,src)
import livery_run as decision


def code():return dict(fit=pin(train.code()),probe=sha(Path(__file__)),score=sha(Path(decision.__file__)))


def order(seq,reverse):return list(seq)[::(-1 if reverse else 1)]


def state(arm,step):
    assert arm in ARMS and step in STATES
    return arm+"_"+str(step)


def panelnames():
    return [(scenario,family,-1)for scenario in old.CROSS[1:]for family in old.STYLES]+list(decks.KEYS)


def questions(key):
    scenario,family,j=key
    if j<0:
        return [[s for q in z for s in q]for z in old.cross(family,scenario)]
    return decks.task(*key)


def practice(i,material,models,rev):
    values={}
    for k in order(range(128),rev):
        index=old.group(i,k)[0]
        for w in order(range(2),rev):
            lines=index[w]
            seen,y=material[2*k+w]
            assert [v for q,v in lines]==y.tolist()
            choice={a:decision.choice(models[a],observed(seen,a.split("_")[0]))for a in order(models,rev)}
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
    d=folder(h,i)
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


def sample(actor,p,models,key,rev):
    questions0=questions(key)
    signals={}
    results={}
    steps=work=0
    for j in order(range(4),rev):
        lines=[v[j]for v in questions0]
        batch,n,b=extract(actor.author,p,lines)
        signals[j]=fingerprint(batch)
        steps+=n;work+=b
        results[j]={k:decision.choice(models[k],observed(batch,k.split("_")[0]))for k in order(models,rev)
                    if key[-1]<0 or k.endswith("_4096")}
    return dict(lines=pin(questions0),n=steps,padded=work,signals=[signals[j]for j in range(4)],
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
    x,y=[read(d/(m+".json"))for m in ("exam","repeat")]
    assert x["cfg"]==y["cfg"]==cfg and x["proof"]==y["proof"]
    assert x["stamp"]==y["stamp"]==pin(x["proof"])
    parts=[]
    for index in range(len(panelnames())):
        a,b=[receipt(d,cfg,index,m)for m in ("exam","repeat")]
        assert a["data"]==b["data"]and x["proof"]["parts"][index]==a["stamp"]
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
    actor,ref=src.load(h,i,"joint")
    root=record["cfg"]["check"]
    assert root["package"]==ref["sha"]and identity(actor)==root["author"]
    p=basis()
    assert fingerprint(p)==root["project"]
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
        if not path.exists():
            t0=time.monotonic()
            data=sample(actor,p,models,key,rev)
            if rev:assert data==receipt(d,cfg,index,"exam")["data"]
            save(path,dict(cfg=pin(cfg),index=index,data=data,stamp=pin(data),seconds=time.monotonic()-t0))
        part=receipt(d,cfg,index,phase)
        if rev:assert part["data"]==receipt(d,cfg,index,"exam")["data"]
        stamps[index]=part["stamp"]
        train.budget(h,i,times[family])
        if len(stamps)%6==0 or len(stamps)==1:
            print("VOCATIVE",i,phase,len(stamps),family,round(time.monotonic()-start,1),flush=True)
    assert identity(actor)==root["author"]and describe(i,models)==cfg
    proof=dict(parts=[stamps[j]for j in range(len(keys))],practice=prior)
    dest=d/(phase+".json")
    if not dest.exists():save(dest,dict(cfg=cfg,proof=proof,stamp=pin(proof),seconds=time.monotonic()-t))
    assert read(dest)["proof"]==proof
    if rev:validated(h,i,models)


if __name__=="__main__":
    setup()
    for k in sys.argv[4:]:run(Path(sys.argv[1]),int(k),sys.argv[3])
