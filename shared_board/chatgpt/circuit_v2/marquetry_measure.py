"""MARQUETRY. Read the numerical choices. No contact in this diagnostic authorises a device."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import marquetry_fit as fit
import marquetry_sums as sums
from marquetry_fit import w,pin,torch,fingerprint,studio,path,sha,save,read,guard
import latchkey_cell as lc
import threader2_fit as past
from loom_counts import rows
from report import output


def stamp():
    return {**fit.code(),**past.code(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
               ("marquetry_measure","marquetry_sums")}}


@torch.no_grad()
def run(home,i,phase):
    assert phase in ("exam","repeat")
    start=time.monotonic()
    guard(home,start)
    back=phase=="repeat"
    deck=w.deck()
    assert pin(deck)==sums.PIN==fit.DECK
    author=studio.load_model(home,i,"mixed")
    s=author.surface
    s.mem={}
    floor=author.net.floor
    old=author.net.floor.initial(len(deck))
    pre=s.lines([u[2]for u in deck])
    bank=floor(old,pre)[0]
    assert not old.any()and bank.abs().max()<=1.
    source=studio.evidence(i,"mixed")["model"]
    assert source==fingerprint(author.net.state_dict())
    nets={}
    proofs={}
    for a in ("earlier",*w.ARMS):
        model,r=(past.load(home,i,"rc")if a=="earlier"else fit.load(home,i,a))
        assert r["cfg"]["view"]==fingerprint(s.body)and source==r["cfg"]["writer"]
        nets[a]=model
        proofs[a]=dict(cfg=pin(r["cfg"]),model=fingerprint(model.state_dict()),file=r["mark"]["file"])
    assert proofs["return"]["model"]!=proofs["mean"]["model"]
    questions=[z[0]for row in deck for z in row[-1]]
    results={}
    timing={a:0 for a in w.FITS}
    for j in sorted(range(0,len(questions),36),reverse=back):
        guard(home,start)
        records={}
        lines=questions[j:j+36]
        seen=s.lines(lines)
        valid=seen[2]
        state=bank[torch.arange(j,j+36)//9]
        addr=floor.activity(seen)[0]
        x=fit.cell.observe(seen,addr,state)
        for a in (w.FITS[::-1]if back else w.FITS):
            t=time.monotonic()
            if a=="earlier":u,v=lc.score(nets[a],seen,addr,state)
            else:u,v=nets["return"if a=="cut"else a](x,valid,a=="cut")
            timing[a]+=time.monotonic()-t
            assert u.shape==(36,5)and v.shape==(36,valid.size(1)+1)
            assert u.isfinite().all()and v.isfinite().all()and not v.softmax(1)[:,1:][~valid].any()
            records[a]=dict(act=u.tolist(),loc=v.tolist())
        assert records["cut"]["loc"]==records["return"]["loc"]
        results[str(j)]=records
    for k,v in nets.items():assert fingerprint(v.state_dict())==proofs[k]["model"]
    assert source==fingerprint(author.net.state_dict())
    data=dict(deck=sums.PIN,seed=i,writer=source,source=stamp(),state=fingerprint(bank),models=proofs,log=results)
    dest=path(home,i)/(phase+".json")
    if back:assert data==read(path(home,i)/"exam.json")["proof"]
    if dest.exists():assert data==read(dest)["proof"]
    else:save(dest,dict(proof=data,mark=pin(data),timing=timing,seconds=time.monotonic()-start))
    print("MARQUETRY",i,phase,pin(data)[:16],round(time.monotonic()-start,3),flush=True)


def rank(values):
    n=max(range(len(values)),key=values.__getitem__)
    d=values[n]-max(v for k,v in enumerate(values)if k!=n)
    return n,int(d<=1.e-6),round(d*1.e6)


def report(home):
    deck=w.deck()
    assert pin(deck)==sums.PIN==fit.DECK
    fits=[]
    steps=[]
    trials=[]
    for i in (1,2,3):
        d=path(home,i)
        x,y=[read(d/(n+".json"))for n in ("exam","repeat")]
        p=x["proof"]
        assert p==y["proof"]and pin(p)==y["mark"]==x["mark"]and p["source"]==stamp()
        assert p["seed"]==i and p["deck"]==sums.PIN
        before,=[r for r in rows("fits","threader2")if r["seed"]==i and r["arm"]=="rc"]
        assert p["models"]["earlier"]["model"]==before["model"]
        for a in w.ARMS:
            model,r=fit.load(home,i,a)
            cfg=r["cfg"]
            proof=p["models"][a]
            assert proof["cfg"]==pin(cfg)and proof["model"]==fingerprint(model.state_dict())
            assert proof["file"]==r["mark"]["file"]
            pre=read(path(home,i,a)/"pre.json")
            key=dict(seed=i,arm=a)
            fits.append(dict(**key,parameters=cfg["added"],writer=cfg["writer"],model=proof["model"],
                    source=pin(p["source"]),initial=cfg["first"],practice=cfg["practice"],payload=cfg["payload"],
                    schedule=cfg["order"],updates=cfg["steps"],exposure=sum(s["seen"]for s in r["rows"]),
                    replay=r["replay"],start100=pre["mark"]["file"],final=proof["file"],earlier=before["model"],
                    exam=x["mark"],repeat=sha(d/"repeat.json"),deck=p["deck"],memory=p["state"],
                    pre_ms=round(pre["seconds"]*1000),fit_ms=round(r["seconds"]*1000),
                    first_us=round(1.e6*x["timing"][a]),reverse_us=round(1.e6*y["timing"][a])))
            for z in r["rows"]:
                steps.append(dict(**key,j=z["j"],batch=z["index"],n=z["seen"],padded=z["padded"],
                     addresses=z["addresses"],active=z["active"],right=z["ok"],grad=round(1.e6*z["norm"]),
                     loss=round(1.e6*z["loss"]),model=z.get("model",""),optimizer=z.get("optimizer","")))
        for a in w.FITS:
            for n,(panel,j,pre,roles,first,front,task)in enumerate(deck):
                for k,(line,y,pos)in enumerate(task):
                    batch,t=divmod(n*9+k,36)
                    log=p["log"][str(36*batch)][a]
                    action,tie,d=rank(log["act"][t])
                    pick,equal,delta=rank(log["loc"][t])
                    act=int(not tie and action==y)
                    focus=int(pos==-1 or (not equal and pick==pos))
                    trials.append(dict(seed=i,arm=a,panel=panel,j=j,k=k,label=y,site=pos,
                                act=action,where=pick,tie=tie,equal=equal,margin=d,gap=delta,action=act,
                                focus=focus,right=act*focus,prompt=pin(line),loc=pin(log["loc"][t]),value=pin(log["act"][t])))
    data=dict(fits=fits,steps=steps,contacts=trials)
    data.update(sums.checks(data))
    for k,v in data.items():
        for j in range(0,len(v),432):output(f"marquetry_{k}_{j//432+1:03d}.csv",v[j:j+432])
    sums.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[2]=="grade":report(Path(sys.argv[1]))
    else:
        for tag in sys.argv[3:]:run(Path(sys.argv[1]),int(tag),sys.argv[2])
