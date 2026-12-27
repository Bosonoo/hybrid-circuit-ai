"""Run frozen checks twice including original THREADER. No model parameters adjusted."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import threader_fit as original
import threader2_fit as revised
from threader2_fit import torch,sha,path,make,read,save,fingerprint,pin,guard
from threader2_extra import METHODS,DIGEST,ARMS,extra,assess,verify
from loom_counts import rows,buckets
from report import output


@torch.no_grad()
def examine(home,i,back):
    t=time.monotonic()
    guard(home,t)
    cases=extra()
    assert pin(cases)==DIGEST
    surface=revised.get_surface(home,i)
    features=fingerprint(surface.body)
    batches={j:make(surface,[q[-3:]for q in cases[j:j+32]])for j in range(0,len(cases),32)}
    models=[]
    for method,source in zip(METHODS,(original,revised),strict=True):
        for a in ARMS:
            net,r=source.load(home,i,a)
            assert r["cfg"]["view"]==features
            models.append((method,a,net,r))
    result={}
    for method,a,net,r in reversed(models)if back else models:
        tag=method+a
        first=fingerprint(net.state_dict())
        scores={}
        for j in sorted(batches,reverse=back):
            x,v,y,z=batches[j]
            logits,sites=net(x,v)
            assert logits.isfinite().all() and sites.isfinite().all()
            assert logits.shape==(32,5)and sites.shape==(32,v.size(1)+1)
            scores[str(j)]=[list(row)for row in zip(logits.tolist(),sites.tolist(),strict=True)]
        result[tag]=dict(model=first,cfg=pin(r["cfg"]),scores=scores)
        assert fingerprint(net.state_dict())==first
        guard(home,t)
    proof=dict(version=sha(Path(__file__)),source=sha(Path(__file__).with_name("threader2_extra.py")),
               extra=DIGEST,feature=features,seed=i,models=result)
    dest=path(home,i)/("xrepeat.json" if back else "xexam.json")
    if back:assert proof==read(path(home,i)/"xexam.json")["proof"]
    if dest.exists():assert proof==read(dest)["proof"]
    else:save(dest,dict(proof=proof,pin=pin(proof),seconds=time.monotonic()-t))
    print(i,"repeat"if back else "first",pin(proof)[:12],flush=True)


def grade(home):
    runs=[];trials=[]
    cases=extra()
    for i in range(1,4):
        f,g=[path(home,i)/(q+".json")for q in ("xexam","xrepeat")]
        x,y=read(f),read(g)
        z=x["proof"]
        assert y["proof"]==z and x["pin"]==y["pin"]==pin(z)and z["seed"]==i
        assert z["extra"]==DIGEST and z["version"]==sha(Path(__file__))
        assert z["source"]==sha(Path(__file__).with_name("threader2_extra.py"))
        for lesson,source,label in zip(METHODS,(original,revised),("threader","threader2"),strict=True):
            model=buckets(rows("fits",label),"seed","arm")
            for a in ARMS:
                key=dict(seed=i,lesson=lesson,arm=a)
                net,r=source.load(home,i,a)
                p=z["models"][lesson+a]
                parent,=model[i,a]
                assert p["model"]==parent["model"]==fingerprint(net.state_dict())
                assert p["cfg"]==pin(r["cfg"])and z["feature"]==r["cfg"]["view"]
                hashes=[]
                for j,(k,h,condition,t,text,y,pos) in enumerate(cases):
                    scores,loc=p["scores"][str(j-j%32)][j%32]
                    hashes.append(pin((scores,loc)))
                    def winner(data):
                        n=max(range(len(data)),key=lambda j:data[j])
                        diff=data[n]-max(v for at,v in enumerate(data)if n!=at)
                        return n,int(diff<=1.e-6)
                    pick,tie=winner(scores)
                    chosen,equal=winner(loc)
                    act=int(pick==y and not tie)
                    site=int(pos==chosen and not equal)
                    trials.append(dict(**key,j=j,frame=k,subject=h,group=condition,role=t,turn=pin(text),
                        expected=y,position=pos,predicted=pick,chosen=chosen,tie=tie,equal=equal,
                        action=act,focus=site,right=act*site,value=hashes[-1]))
                runs.append(dict(**key,**{v:parent[v]for v in ("model","writer","initial","exposure","practice","schedule")},
                        extra=DIGEST,exam=x["pin"],repeat=sha(g),code=z["version"],grade=z["source"],receipt=pin(hashes)))
    for name,lines in dict(xrun=runs,xtest=trials,**assess(trials,runs)).items():
        for j in range(0,len(lines),480):
            output(f"threader2_{name}_{j//480+1:03d}.csv",lines[j:j+480])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    if sys.argv[2]=="report":grade(home)
    else:
        assert sys.argv[2]in ("exam","repeat")
        for i in (1,2,3):examine(home,i,sys.argv[2]=="repeat")
