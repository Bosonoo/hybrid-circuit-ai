"""PAPERCLIP. Compare command currents and lexical continuation on the frozen 52M author."""
from pathlib import Path
import sys,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import streetcar_run as s
from streetcar_run import model,read,save,torch,pin,sha,fingerprint
from paperclip_cases import PANELS,LANG,CUTS,original,tasks,syllabus
from endcap_cell import Link
from switchplate_say import freeze
import bookcloth_cell
import billfold_cell

SEAL="0854cdd2215af79654e165898ad75fe5206cabd24f12c3ed3d11a5a6e1958d2d"


def code():
    return dict(street=pin(s.code()),**{n:sha(Path(__file__).with_name(n+".py"))for n in
       ("paperclip_cases","paperclip_run","endcap_cases","endcap_cell","billfold_cell","switchplate_say")})


def folder(h,i):
    d=h/"v2paperclip28"/str(i)
    assert h.is_dir()and d==d.resolve()and not any((q/".git").exists()for q in d.parents)
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(f.stat().st_size for f in (h/"v2paperclip28").rglob("*")if f.is_file())<2*2**30


def trace(speaker,prompts,arm):
    assert arm in CUTS
    net=speaker.net
    native=arm in ("native","double")
    skip=arm in ("skip","double")
    layer=net.threader.layer if native else net.threader
    bank=net.floor.initial(1)
    prior=bookcloth_cell.empty(bank)
    rows=[]
    for prompt in prompts:
        features=speaker.surface.lines([prompt])
        if skip:
            u,_=billfold_cell.step(net.floor,layer,net.switchplate,bank,features,prior,"search")
        else:u=speaker.signals(net,layer,bank,features,prior)
        bank,(sig,mode),_,prior,prime,marks,_,info=u
        assert bank.abs().max()<=1. and sig.isfinite().all()and mode.isfinite().all()
        top=(sig@net.relay.book.t()).topk(2,dim=-1)
        v,=torch.where(top.values[:,:,0]>top.values[:,:,1],top.indices[:,:,0],-1).tolist()
        rows.append(dict(bank=freeze(bank),signals=freeze(sig),command=int(marks[0].argmax()),
             site=int(marks[1].argmax()),read=info[5].item(),hold=info[6].item(),
             mass=marks[0][0].tolist(),lexical=v,prime=freeze(prime)))
    return rows


def collect(actor,i):
    out={}
    for a in CUTS:
        def group(d):
            return [trace(actor.author,[v[1]for v in t["turns"]],a)for t in tasks(i,d)]
        out[a]={d:group(d)for d in PANELS}
        print("PAPERCLIP",i,a,"contact",pin(out[a])[:12],flush=True)
    return out


def verify(r,f):
    for key in ("bank","signals","prime"):assert r[key]==f[key]
    assert r["lexical"]==[f["lexical"]]and r["choice"]==[f["command"]]and r["location"]==[f["site"]]
    assert r["read"]==[f["read"]]and r["hold"]==[f["hold"]]


def emit(actor,prompts,facts):
    state=None;logs=[]
    for sentence,y in zip(prompts,facts,strict=True):
        r,state=actor.author.say([sentence],state,limit=128)
        verify(r,y)
        logs.append(dict(record=r,state=fingerprint(state)))
    return logs


def execute(h,i,phase):
    assert i in (1,2,3)and syllabus(i)==SEAL and phase in ("contact","exam","repeat")
    d=folder(h,i)
    d.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    guard(h,start)
    actor,rec,_,_=s.load(h,i)
    net=actor.author.net
    info=dict(seed=i,pack=rec["sha"],model=rec["profile"]["model"],count=rec["profile"]["count"],
                   code=code(),cases=SEAL,engine=str(torch.__version__))
    with model.routed(net,"slow"):
        p=d/"contact.json"
        if phase=="contact":
            data=dict(identity=info,probe=collect(actor,i))
            if p.is_file():assert read(p)["proof"]==data
            else:save(p,dict(proof=data,stamp=pin(data),seconds=time.monotonic()-start))
            guard(h,start)
            assert fingerprint(net.state_dict())==info["model"]
            return
        envelope=read(p)
        z=envelope["proof"]
        assert z["identity"]==info and envelope["stamp"]==pin(z)
        probe=z["probe"]
        layer,link=net.threader,net.treadle
        def order(seq):return list(reversed(seq))if phase=="repeat"else seq
        for a in order(LANG):
            native=a in ("native","joint")
            forward=a in ("forward","joint")
            net["threader"]=layer.layer if native else layer
            net["treadle"]=Link(link,"forward")if forward else link
            ref=probe["native"if native else "present"]
            spent=0.
            for k in order(PANELS):
                t=tasks(i,k)
                for j in order(range(len(t))):
                    begin=time.monotonic()
                    dest=d/f"{phase}_{a}_{k}_{j}.json"
                    assert dest==dest.resolve()
                    if dest.exists():
                        x=read(dest)
                        u=x["proof"]
                        assert x["stamp"]==pin(u)and u["identity"]==info and u["task"]==pin(t[j])
                        assert (a,k,j)==(u["arm"],u["panel"],u["index"])
                        elapsed=x["seconds"]
                    else:
                        data=emit(actor,[c[1]for c in t[j]["turns"]],ref[k][j])
                        u=dict(identity=info,task=pin(t[j]),arm=a,panel=k,index=j,turns=data)
                        elapsed=time.monotonic()-begin
                        save(dest,dict(proof=u,stamp=pin(u),seconds=elapsed))
                    if phase=="repeat":assert u==read(d/f"exam_{a}_{k}_{j}.json")["proof"]
                    spent+=elapsed
                    assert spent<3600
                print("PAPERCLIP",i,phase,a,k,len(t),round(spent,1),flush=True)
                guard(h,begin)
            net["threader"]=layer
            net["treadle"]=link
            assert fingerprint(net.state_dict())==info["model"]


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():
        for i in sys.argv[3:]:execute(Path(sys.argv[1]),int(i),sys.argv[2])
