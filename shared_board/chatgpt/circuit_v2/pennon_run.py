"""PENNON. Project the actual frozen policy before and after interactions and pooling."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pennon_counts as pub
import truss_run as prior
import fairlead_cell as cell
from truss_fit import pin,setup,torch,load,sha,save,read,Floor,fingerprint
from pennon_counts import AXES,ARMS,FIELDS,deck,rows,play
from prompter_cell import passage,H
ROOT="v2pennon29b"


def folder(h,i):
    assert i in (1,2,3)and h==h.resolve()and h.is_dir()
    d=h/ROOT/str(i)
    assert d==d.resolve()and all(not (p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(h,d,t):
    assert time.monotonic()-t<1800 and shutil.disk_usage(h).free>=17*2**30
    assert sum(v.stat().st_size for v in d.rglob("*")if v.is_file())<=128*2**20


def code():return dict(source=pin(prior.code()),run=sha(Path(__file__)),count=sha(Path(pub.__file__)))


def prepared(h,i):
    d=prior.place(h,i)
    r,=[z for z in rows("runs","truss")if z["seed"]==i]
    x,y=(read(d/(k+".json"))for k in ("exam","repeat"))
    proof=x["proof"]
    assert proof==y["proof"]and x["stamp"]==y["stamp"]==pin(proof)==r["exam"]
    assert r["repeat"]==sha(d/"repeat.json")and proof["cfg"]["code"]==prior.code()
    return proof,r


def trace(net,obs):
    actual=net(obs)[0]
    x,_,valid=obs
    live=valid[:,:,None]
    u=net.local(x).tanh()*live
    m=passage(x,valid,net.steps,net.style)
    a,b=u.chunk(2,-1)
    current=u+2.*torch.cat((m@a,m.transpose(1,2)@b),2)*u.roll(H//2,2)
    def parts(v):
        high=v.masked_fill(~live,-1.e4).amax(1)
        average=v.sum(1)/valid.sum(1,True)
        scores=net.intent(torch.cat((high,average),1))
        weight=net.intent.weight.double()
        d=weight[0]-weight[1]
        return scores,high.double()@d[:H],average.double()@d[H:]
    s,hi,av=parts(current)
    _,z_hi,z_av=parts(u)
    assert torch.equal(s.log_softmax(-1)[:,:2],actual[:,:2])
    link=actual[:,0]-actual[:,1]
    bias=net.intent.bias.double()
    discrepancy=(hi+av+bias[0]-bias[1]-link.double()).abs().max()
    assert discrepancy.item()<=.0001
    best=actual.topk(2,1).values
    margin=best[:,0]-best[:,1]
    # Public lead/gap preserve multiplication in the original dtype.
    cols=[actual.argmax(1)]+[(v*1.e6).round().long()for v in (margin,link,hi,av,z_hi,z_av,(bias[0]-bias[1]).expand_as(hi))]
    return torch.stack(cols,1).tolist(),int(torch.ceil(discrepancy*1.e6))


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")
    t=time.monotonic()
    d=folder(h,i)
    guard(h,d,t)
    proof,r=prepared(h,i)
    floor=Floor(h,out,i)
    state,_=floor.contact(floor.empty(24),floor.surface.lines([x["start"]for x in play("direct")]))
    reference=fingerprint(state)
    assert floor.mark==proof["cfg"]["base"]and {reference}=={v["original"]for v in proof["conflict"]}
    nets={a:load(h,i,a)[0]for a in ARMS}
    for a,net in nets.items():
        assert net.style==a and fingerprint(net.state_dict())==proof["cfg"]["model"][a]
    bank=deck()
    cfg=dict(seed=i,code=code(),engine=str(torch.__version__),exam=r["exam"],anchor=reference,deck=pin(bank))
    path=d/(phase+".json")
    assert path==path.resolve()
    reverse=phase=="repeat"
    order=lambda seq:list(seq)[::(-1 if reverse else 1)]
    if not path.exists():
        results={};error=0
        for name in order(bank):
            cases=bank[name]
            for pos,ax in order(enumerate(AXES)):
                cmds=[case[pos//2][pos%2]for case in cases]
                obs=cell.observe(floor.layer,floor.surface.lines(cmds),state[0])
                for a in order(nets):
                    value,err=trace(nets[a],obs)
                    error=max(error,err)
                    results[a,name,ax]=value
            guard(h,d,t)
        assert reference==fingerprint(state)and floor.digest()==floor.mark["weights"]
        for a,net in nets.items():assert fingerprint(net.state_dict())==proof["cfg"]["model"][a]
        items=[]
        for arm in ARMS:
            for name in bank:
                for j,pair in enumerate(bank[name]):
                    row=dict(seed=i,arm=arm,task=name,j=j,messages=pin([m for p in pair for m in p]))
                    for ax in AXES:
                        row.update({ax+"_"+k:y for k,y in zip(FIELDS,results[arm,name,ax][j],strict=True)})
                    items.append(row)
        earlier=h/"v2pennon29"/str(i)/path.name
        if earlier.is_file():
            u=read(earlier)
            assert pin(u["proof"])==u["stamp"]
            assert u["proof"]["error"]==error
            assert u["proof"]["items"]==[{k:v for k,v in r.items()if not k.endswith("_bias")}for r in items]
        record=dict(cfg=cfg,error=error,items=items)
        if reverse:assert record==read(d/"exam.json")["proof"]
        save(path,dict(proof=record,seconds=time.monotonic()-t,stamp=pin(record)))
    q=read(path)
    assert q["proof"]["cfg"]==cfg and pin(q["proof"])==q["stamp"]
    if reverse:assert q["proof"]==read(d/"exam.json")["proof"]
    print("PENNON",i,phase,len(q["proof"]["items"]),q["proof"]["error"],q["stamp"],round(q["seconds"],2))
    guard(h,d,t)


def report(h):
    from report import output
    items=[];runs=[]
    for i in (1,2,3):
        if not (h/ROOT/str(i)/"repeat.json").is_file():continue
        d=folder(h,i)
        x,y=(read(d/(p+".json"))for p in ("exam","repeat"))
        r=x["proof"]
        assert r==y["proof"]and x["stamp"]==pin(r)==y["stamp"]
        cfg=r["cfg"]
        assert cfg["seed"]==i and cfg["code"]==code()and cfg["engine"]==str(torch.__version__)
        block=r["items"]
        runs.append(dict(seed=i,code=pin(code()),deck=cfg["deck"],exam=cfg["exam"],anchor=cfg["anchor"],
             n=len(block),engine=cfg["engine"],items=pin(block),mark=x["stamp"],repeat=sha(d/"repeat.json"),
             error=r["error"],ms=round(x["seconds"]*1000),again=round(y["seconds"]*1000)))
        items.extend(block)
    table=dict(runs=runs,items=items,**pub.total(runs,items))
    for k,v in table.items():
        for j in range(0,len(v),768):output(f"pennon_{k}_{j//768+1:03d}.csv",v[j:j+768])
        assert list(rows(k,"pennon"))==v
    pub.verify()


if __name__=="__main__":
    setup()
    if sys.argv[3]=="grade":report(Path(sys.argv[1]))
    else:
        for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
