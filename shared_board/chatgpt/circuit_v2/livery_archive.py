"""Secondary LIVERY report. Preserve the originally sealed programs and replay hashes.
Record every residual against earlier batches, require identical decisions and order classes.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from livery_run import (read,sha,setup,torch,code,pin,rows,anchors,buckets,ARMS,AXES,ALL,group,DECK,
                        ROOT,folder,pub,masks)


def match(i,labels,raw):
    tally=0
    residuals=[]
    for arm,block in buckets((r for r in rows("commands","truss")if r["seed"]==i and r["arm"]in ARMS),"arm").items():
        for (f,a,b,j),r in anchors({(z["scenario"],z["family"],z["j"]):z for z in block}):
            key=f,a,b
            sample=raw[key][arm[0]]
            assert r["messages"]==labels[key][j]
            for name,field in zip(AXES,sample,strict=True):
                d,g,u=field[j]
                x,y,z=[r[name+"_"+v]for v in ("decision","gap","lead")]
                assert d==x and (g==0)==(y==0)and (u>0)==(z>0)and (u<0)==(z<0)
                assert max(abs(g-y),abs(u-z))<=10
                if g!=y or u!=z:
                    residuals.append(dict(seed=i,arm=arm[0],family=f,frame=a,verb=b,j=j,axis=name,
                                          decision=d,gap=g,lead=u,delta_gap=g-y,delta_lead=u-z))
            tally+=1
    assert tally==len(ARMS)*288
    return tally,residuals


def project(i,labels,raw):
    checks,residuals=match(i,labels,raw)
    collection=[]
    assert pin([pin(group(*key))for key in ALL])==DECK
    for arm in ARMS:
        for key in ALL:
            f,a,b=key
            value=raw[key][arm]
            collection.append(dict(seed=i,arm=arm,family=f,frame=a,verb=b,lines=pin(labels[key]),
                                   outputs=pin(value),**masks(value)))
    return checks,collection,residuals


def report(h):
    from report import output
    labels={k:[pin(l)for l in group(*k)]for k in ALL}
    items=[];runs=[];noise=[]
    for i in (1,2,3):
        if not (h/ROOT/str(i)/"repeat.json").exists():continue
        d=folder(h,i)
        x,y=(read(d/(p+".json"))for p in ("exam","repeat"))
        r=x["proof"]
        assert r==y["proof"]and x["stamp"]==pin(r)==y["stamp"]
        cfg=r["cfg"]
        assert cfg["seed"]==i and cfg["code"]==code()and cfg["engine"]==str(torch.__version__)and cfg["deck"]==DECK
        hits,block,delta=project(i,labels,dict(zip(ALL,r["groups"],strict=True)))
        runs.append(dict(seed=i,code=pin(code()),deck=DECK,exam=cfg["source"],anchor=cfg["anchor"],
                   anchors=hits,strict=int(not delta),residuals=len(delta),report=sha(Path(__file__)),messages=len(ALL)*24*4,items=pin(block),mark=x["stamp"],again=sha(d/"repeat.json"),
                   ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000)))
        items.extend(block)
        noise.extend(delta)
    # public mask comparison to every previous rank label and exact outcome takes place in total
    for r in runs:
        print("LIVERY strict match",r["seed"],r["strict"],"residuals",r["residuals"])
    all_rows=dict(runs=runs,items=items,**pub.total(runs,items))
    if noise:all_rows["residuals"]=noise
    for k,v in all_rows.items():
        for j in range(0,len(v),960):output(f"livery_{k}_{j//960+1:03d}.csv",v[j:j+960])
        assert list(rows(k,"livery"))==v,k
    pub.verify()


if __name__=="__main__":
    assert not sys.flags.optimize
    setup()
    report(Path(sys.argv[1]))
