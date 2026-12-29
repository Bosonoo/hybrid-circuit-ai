"""WINDROSE. Public replay and exposure proofs. Raw messages and weights stay private."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import windrose_run as r
from windrose_run import ARMS,PANELS,KEYS,folder,read,pin,sha,train,setup
import windrose_counts as count
from windrose_counts import rows
from fourfold_counts import masks
from report import output


def flatten(i,p,j,data):
    for a in ARMS:
        y=data["y"][a]
        yield dict(seed=i,arm=a,panel=p,index=j,text=data["text"],signals=pin(data["signals"]),
            readout=pin(y),**masks(y),
            **{f"p{n}_{k}_{l}":t for n,col in enumerate(y)for k,point in enumerate(col)
               for l,t in enumerate(point)})


def export(h,i):
    d=folder(h,i)
    m,rec=train.weights(h,i)
    cfg=r.cfg(h,i,rec)
    x,y=[read(d/(a+".json"))for a in ("exam","repeat")]
    assert x==y and pin(x["proof"])==x["hash"]and x["proof"]["cfg"]==cfg
    baseline=read(train.x.folder(h,i)/"material.json")
    assert cfg['source']==baseline['cfg']
    fits=[];steps=[];items=[];probes=[]
    time0=time1=n=w=0
    for a,t in rec.items():
        inp=baseline["parts"]["crossed"]
        k="pieces"
        assert pin(baseline)==t["cfg"]["data"]
        fits.append(dict(seed=i,arm=a,parameters=t["cfg"]["n"],examples=32*len(t["rows"]),words=sum(q["words"]for q in t["rows"]),
                cache_pieces=sum(q[k]for q in inp),cache_work=sum(q["padded"]for q in inp),
                cache_ms=sum(q["ms"]if "ms"in q else round(q["seconds"]*1000)for q in inp),
                fit_ms=round(1000*t["seconds"]),replay=t["replay"],settings=pin(t["cfg"]),
                start=t["cfg"]["start"],finish=t["mark"]["file"],signals=pin(inp),
                model=t["rows"][-1]["model"],proof=pin(t["rows"])))
        for u in t["rows"]:
            steps.append(dict(seed=i,arm=a,**{k:u[k]for k in
                 ("step","batch","mirror","words","loss","norm","correct","groups")},
                   nll=u.get("nll",u["loss"]),change=u.get("change",0),model=u.get("model","none"),optimizer=u.get("optimizer","none")))
    for p in PANELS:
        for j in range(len(KEYS[p])):
            a,b=[r.readone(d,p,j,cfg,s)for s in ("exam","repeat")]
            assert a["data"]==b["data"]and a["mark"]==x["proof"]["parts"][p][j]
            if p!="confirm":assert a["data"]["y"]["crossed"]==r.prior(h,i,p,j)["y"]["crossed"]
            samples=a["data"]
            items.extend(flatten(i,p,j,samples))
            for mode in ARMS[1:]:
                probe=samples["probes"][mode]
                assert len(probe)==4
                probes.append(dict(seed=i,panel=p,index=j,arm=mode,text=samples["text"],signals=pin(samples["signals"]),
                          **{k:sum(row[k]for row in probe)for k in ("n","negative","opposite")},
                          **{f"{k}{n}":"v"+"".join(str(v)for v in row[k])for n,row in enumerate(probe)
                             for k in ("cut","pause")}))
            time0+=a["ms"];time1+=b["ms"];n+=a["data"]["pieces"];w+=a["data"]["padded"]
    block=dict(fits=fits,steps=steps,items=items,probes=probes)
    run=dict(seed=i,code=pin(cfg),deck=cfg["questions"],engine=cfg["engine"],
               package=cfg["source"]["package"],exam=sha(d/"exam.json"),repeat=sha(d/"repeat.json"),
               stamp=x["hash"],exam_ms=time0,repeat_ms=time1,exam_pieces=n,padded=w,
               **{k:pin(z)for k,z in block.items()})
    return dict(runs=[run],**block)


def emit(h):
    assert ARMS==count.ARMS
    tables={k:[]for k in count.RAW}
    for i in (1,2,3):
        if not (h/"v2windrose29"/str(i)/"repeat.json").exists():continue
        for k,v in export(h,i).items():tables[k].extend(v)
    tables.update(count.total(tables))
    for k,content in tables.items():
        size=131 if k=="items"else 1024
        for j in range(0,len(content),size):
            output(f"windrose_{k}_{j//size+1:03d}.csv",content[j:j+size])
        assert list(rows(k,"windrose"))==content,k
    count.verify()


if __name__=="__main__":
    setup()
    emit(Path(sys.argv[1]))
