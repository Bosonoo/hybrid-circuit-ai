"""THREADER2 admission check. Privileged five-way grading, no language outcome."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import threader2_fit as train
from threader2_fit import torch,w,pin,read,save,sha,fingerprint,path,make,guard
from threader2_cases import ARMS,probe,schedule
from report import output
import threader2_sums as sums


@torch.no_grad()
def run(home,i,phase):
    assert phase in ("exam","repeat")
    t=time.monotonic()
    guard(home,t)
    d=path(home,i)
    surface=train.get_surface(home,i)
    lex=w.Lexicon(home,i)
    questions=schedule(lex)
    prompts=probe(lex)
    assert pin(questions)==train.DECK and pin(prompts)==train.CHECK
    data={}
    times={}
    back=phase=="repeat"
    order=list(range(0,len(prompts),32))
    fn=sha(Path(__file__))
    for a in ARMS[::-1]if back else ARMS:
        net,receipt=train.load(home,i,a)
        assert receipt["cfg"]["view"]==fingerprint(surface.body)
        model=fingerprint(net.state_dict())
        story={}
        duration=0.
        for j in (order[::-1]if back else order):
            q=prompts[j:j+32]
            x,valid,expected,key=make(surface,q)
            tick=time.perf_counter()
            scores,sites=net(x,valid)
            duration+=time.perf_counter()-tick
            assert scores.isfinite().all()
            assert sites.isfinite().all()and sites.shape[1]==valid.size(1)+1
            story[str(j)]=dict(labels=expected.tolist(),key=key.tolist(),raw=scores.tolist(),
                    sites=sites.tolist(),words=valid.sum(1).tolist())
        assert fingerprint(net.state_dict())==model
        data[a]=dict(mark=model,cfg=pin(receipt["cfg"]),story=story)
        times[a]=duration
    z=dict(seed=i,code=fn,deck=pin(questions),probe=pin(prompts),values=data)
    if back:assert read(d/"exam.json")["proof"]==z
    out=d/(phase+".json")
    if out.exists():assert read(out)["proof"]==z
    else:save(out,dict(proof=z,seconds=time.monotonic()-t,work=times,hash=pin(z)))
    guard(home,t)
    print("THREADER2",i,phase,pin(z)[:12],round(time.monotonic()-t,2),flush=True)


def collect(home):
    runs=[];trials=[];curves=[]
    for i in (1,2,3):
        d=path(home,i)
        x,y=[read(d/(n+".json"))for n in ("exam","repeat")]
        z=x["proof"]
        assert z==y["proof"]and x["hash"]==y["hash"]==pin(z)and z["seed"]==i
        assert z["code"]==sha(Path(__file__))and z["deck"]==train.DECK and z["probe"]==train.CHECK
        lex=w.Lexicon(home,i)
        questions=schedule(lex)
        prompts=probe(lex)
        assert pin(prompts)==z["probe"]
        for a in ARMS:
            p=z["values"][a]
            net,r=train.load(home,i,a)
            cfg=r["cfg"]
            assert fingerprint(net.state_dict())==p["mark"]and pin(cfg)==p["cfg"]
            pre=read(path(home,i,a)/"pre.json")
            key=dict(seed=i,arm=a)
            runs.append(dict(**key,writer=cfg["writer"],source=pin(cfg["code"]),method=z["code"],
                parameters=cfg["added"],units=net.units,initial=cfg["first"],model=p["mark"],
                updates=cfg["steps"],exposure=sum(u["seen"]for u in r["rows"]),replay=r["replay"],
                practice=cfg["practice"],probe=z["probe"],schedule=cfg["order"],input_hash=cfg["payload"],
                start100=pre["mark"]["file"],final=r["mark"]["file"],exam=x["hash"],repeat=sha(d/"repeat.json"),
                pre_ms=round(pre["seconds"]*1000),fit_ms=round(r["seconds"]*1000),
                first_us=round(1e6*x["work"][a]),reverse_us=round(1e6*y["work"][a])))
            for u in r["rows"]:
                curves.append(dict(**key,j=u["j"],batch=u["index"],n=u["seen"],padded=u["padded"],
                      addresses=u["addresses"],active=u["active"],
                      loss=round(1e6*u["loss"]),grad=round(1e6*u["norm"]),right=u["ok"],
                      model=u.get("model",""),optimizer=u.get("optimizer","")))
            for j,(text,expected,target)in enumerate(prompts):
                record=p["story"][str(j-j%32)]
                scores=record["raw"][j%32]
                assert expected==record["labels"][j%32]and len(scores)==5
                k=max(range(5),key=lambda t:scores[t])
                margin=scores[k]-max(scores[t]for t in range(5)if t!=k)
                tied=margin<=1.e-6
                sites=record["sites"][j%32]
                assert target==record["key"][j%32]
                l=max(range(len(sites)),key=lambda u:sites[u])
                dist=sites[l]-max(sites[u]for u in range(len(sites))if u!=l)
                assert l<=record["words"][j%32]
                equal=dist<=1.e-6
                action=int(k==expected and not tied)
                focus=int(target<0 or (target==l and not equal))
                trials.append(dict(**key,j=j,expected=expected,out=k,site=target,address=l,
                    tie=int(tied),equal=int(equal),action=action,focus=focus,right=action*focus,
                    margin=round(1e6*margin),gap=round(1e6*dist),turn=pin(text),value=pin((scores,sites))))
    data=dict(fits=runs,steps=curves,contacts=trials)
    data.update(sums.count(data))
    for name,records in data.items():
        for b in range(0,len(records),480):
            output(f"threader2_{name}_{b//480+1:03d}.csv",records[b:b+480])
    sums.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[2]=="report":collect(Path(sys.argv[1]))
    else:
        for x in sys.argv[3:]:run(Path(sys.argv[1]),int(x),sys.argv[2])
