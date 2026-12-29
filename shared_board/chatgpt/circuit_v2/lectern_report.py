"""Public record for LECTERN. Never include private features, unredacted messages or model states."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lectern_counts as counts
import vocative_run as parent
from lectern_run import (train,old,folder,read,validated,project,panelnames,state,ARMS,STATES,pin,setup,sha)
from livery_counts import masks,rows
from report import output
from helmsman_fit import stream


def ms(t):return round(1000*t)


def export(h,i):
    d=folder(h,i)
    prior=parent.folder(h,i)
    seal=read(prior/"teaching.json")
    check=read(prior/"check.json")
    assert seal["cfg"]==train.source.origin(h,i)
    x,y,parts=validated(h,i,project(h,i))
    cfg=x["cfg"]
    memo=seal["parts"]
    import lectern_signals as verified
    cache=read(verified.folder(h,i)/"check.json")
    assert pin(cache)==x["proof"]["cache"]
    assert len(memo)==16
    for j,v in enumerate(memo):
        assert v["file"]==sha(prior/f"part{j}.pt")and v["i"]==j
    fits=[];steps=[];practice=[];items=[];phrases=[]
    manifest=old.manifest(i)
    for arm in ARMS:
        _,entry=train.load(h,i,arm,seal)
        z=entry["cfg"]
        d0=(prior if arm in train.TAPS else d)/arm
        r=read(d0/"pre.json")
        assert z["lr"]==.004 and z["order"]==pin(stream(i)*4)
        fits.append(dict(seed=i,arm=arm,config=pin(z),origin=z["start"],n=z["n"],order=z["order"],
            updates=z["steps"],words=sum(v["words"]for v in entry["rows"]),replay=entry["replay"],
            log=pin(entry["rows"]),pre=sha(d0/"pre.json"),fit=sha(d0/"fit.json"),
            start_ms=ms(r["seconds"]),fit_ms=ms(entry["seconds"]),restart=r["mark"]["file"],
            at=entry["middle"]["file"],checkpoint=entry["mark"]["file"],
            first=cfg["models"][state(arm,1024)],last=cfg["models"][state(arm,4096)]))
        for j in range(128,4097,128):
            block=entry["rows"][j-128:j]
            steps.append(dict(seed=i,arm=arm,step=j,words=sum(q["words"]for q in block),
                                loss=sum(q["loss"]for q in block),correct=sum(q["correct"]for q in block),
                groups=sum(q["groups"]for q in block),model=block[-1]["model"],optimizer=block[-1]["optimizer"],
                exposure=pin([[q[k]for k in ("step","batch","mirror","words")]for q in block]),mark=pin(block)))
        for step in STATES:
            k=state(arm,step)
            for j,(rec,ref)in enumerate(zip(x["proof"]["practice"],manifest["practice"],strict=True)):
                a,b,c,e=[v[0]for v in rec[k]]
                practice.append(dict(seed=i,arm=arm,step=step,j=j,family=ref["family"],a=a,b=b,c=c,d=e,
                           messages=ref["messages"],readout=pin(rec[k])))
            for (name,f,j),(part,u,v)in zip(panelnames(),parts,strict=True):
                if j>=0 and step!=4096:continue
                q=part["outputs"][k]
                tag=dict(seed=i,arm=arm,readout=pin(q),signals=pin(part["signals"]),**masks(q),
                         **{f"{idx}_{n}_{w}":e for idx,group in enumerate(q)for n,v0 in enumerate(group)
                            for w,e in enumerate(v0)})
                if j<0:
                    rec=pin([r["messages"]for r in manifest[name]if r["family"]==f])
                    items.append(dict(**tag,step=step,scenario=name,family=f,messages=rec,exam=part["lines"]))
                else:phrases.append(dict(**tag,frame=name,separator=f,pair=j,messages=part["lines"]))
    values=dict(fits=fits,steps=steps,practice=practice,items=items,phrases=phrases)
    run=dict(seed=i,code=pin(cfg["code"]),engine=cfg["engine"],deck=cfg["practice"],extra=cfg["extra"],
           author=check["cfg"]["author"],package=check["cfg"]["package"],project=check["cfg"]["project"],
           maxerror=check["cfg"]["maxerror"],prefix=check["cfg"]["cut"],serial_ms=ms(check["serial"]),
           signals=pin(cache),signal_ms=cache["ms"],signal_bytes=cache["bytes"],
        blocks=pin(memo),batches=len(memo)*16,tokens=sum(r["n"]for r in memo),work=sum(r["padded"]for r in memo),
           cache_ms=ms(sum(r["seconds"]for r in memo)),queries=len(parts)*4*24,
           exam_ms=ms(sum(u for _,u,v in parts)),repeat_ms=ms(sum(v for _,u,v in parts)),
           pieces=sum(q["n"]for q,u,v in parts),padded=sum(q["padded"]for q,u,v in parts),
           proof=x["stamp"],exam=sha(d/"exam.json"),repeat=sha(d/"repeat.json"),
           **{k:pin(v)for k,v in values.items()})
    return dict(runs=[run],**values)


def emit(h):
    setup()
    tables={k:[]for k in counts.RAW}
    for i in (1,2,3):
        if not (h/"v2lectern29"/str(i)/"repeat.json").exists():continue
        for k,v in export(h,i).items():tables[k].extend(v)
    assert tables["runs"]
    tables.update(counts.total(tables))
    for k,content in tables.items():
        size=128 if k in ("items","phrases")else 1024
        for j in range(0,len(content),size):
            output(f"lectern_{k}_{j//size+1:03d}.csv",content[j:j+size])
        assert list(rows(k,"lectern"))==content,k
    counts.verify()


if __name__=="__main__":emit(Path(sys.argv[1]))
