"""UPBEATR admission check. Privileged five-way grading, no language outcome."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import upbeatr_fit as train
from upbeatr_fit import torch,w,pin,read,save,sha,fingerprint,path,make,guard
from upbeatr_cases import PANELS,ARMS,probe,deck
from report import output
import upbeatr_sums as sums


@torch.no_grad()
def run(home,i,phase):
    assert phase in ("exam","repeat")
    t=time.monotonic()
    guard(home,t)
    d=path(home,i)
    surface=train.get_surface(home,i)
    questions=deck(w.Lexicon(home,i))
    prompts=probe(questions)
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
            x,valid,expected=make(surface,q)
            tick=time.perf_counter()
            scores=net(x,valid)
            duration+=time.perf_counter()-tick
            assert scores.isfinite().all()
            for k in range(0,32,2):
                if j+k>=384:break
                panel=PANELS[((k+j)%8)//2]
                if panel in ("source","order"):
                    transformed=train.cell.canonical(x[k:k+2],valid[k:k+2])
                    assert torch.equal(valid[k],valid[k+1])and torch.equal(transformed[0],transformed[1])
                    if a=="sorted":assert torch.equal(scores[k],scores[k+1])
            story[str(j)]=dict(labels=expected.tolist(),raw=scores.tolist(),words=valid.sum(1).tolist())
        assert fingerprint(net.state_dict())==model
        data[a]=dict(mark=model,cfg=pin(receipt["cfg"]),story=story)
        times[a]=duration
    z=dict(seed=i,code=fn,deck=pin(questions),probe=pin(prompts),values=data)
    if back:assert read(d/"exam.json")["proof"]==z
    out=d/(phase+".json")
    if out.exists():assert read(out)["proof"]==z
    else:save(out,dict(proof=z,seconds=time.monotonic()-t,work=times,hash=pin(z)))
    guard(home,t)
    print("UPBEATR",i,phase,pin(z)[:12],round(time.monotonic()-t,2),flush=True)


def collect(home):
    runs=[];trials=[];curves=[]
    for i in (1,2,3):
        d=path(home,i)
        x,y=[read(d/(n+".json"))for n in ("exam","repeat")]
        z=x["proof"]
        assert z==y["proof"]and x["hash"]==y["hash"]==pin(z)and z["seed"]==i
        assert z["code"]==sha(Path(__file__))and z["deck"]==train.DECK and z["probe"]==train.CHECK
        questions=deck(w.Lexicon(home,i))
        prompts=probe(questions)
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
                      loss=round(1e6*u["loss"]),grad=round(1e6*u["norm"]),right=u["ok"],
                      model=u.get("model",""),optimizer=u.get("optimizer","")))
            for j,(text,expected)in enumerate(prompts):
                record=p["story"][str(j-j%32)]
                scores=record["raw"][j%32]
                assert expected==record["labels"][j%32]and len(scores)==5
                k=max(range(5),key=lambda t:scores[t])
                margin=scores[k]-max(scores[t]for t in range(5)if t!=k)
                tied=margin<=1.e-6
                panel=PANELS[j%8//2]if j<384 else "ordinary"
                trials.append(dict(**key,j=j,panel=panel,expected=expected,predicted=k,tied=int(tied),
                    right=int(k==expected and not tied),margin=round(1e6*margin),turn=pin(text),value=pin(scores)))
    data=dict(fits=runs,steps=curves,contacts=trials)
    data.update(sums.count(data))
    for name,records in data.items():
        for b in range(0,len(records),480):
            output(f"upbeatr_{name}_{b//480+1:03d}.csv",records[b:b+480])
    sums.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[2]=="report":collect(Path(sys.argv[1]))
    else:
        for x in sys.argv[3:]:run(Path(sys.argv[1]),int(x),sys.argv[2])
