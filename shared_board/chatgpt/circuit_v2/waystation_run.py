"""WAYSTATION. Couple spelling and addressing at the next pulse. No examiner target in decide()."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import waystation_cases as c
import roundabout_run as parent
from roundabout_run import torch,F,lab,base,load_base,load,fingerprint,save,pin,read,studio,sha,check_old
ROOT="v2waystation28"
DECK="91f8e37ef08ec38416de927da43ea4118104f194f29b2e3d3324f7d409af4712"


def code():
    return dict(previous=pin(parent.code()),run=sha(Path(__file__)),cases=sha(Path(c.__file__)))


def restore(raw,floor,key):
    # Probabilities of independent spelling sites, no list of likely words.
    p=floor.spell(raw[...,64:].reshape(-1,6,32)).softmax(-1)
    end=p[:,:,3]
    sign=p[:,:5]@key-end[:,:5,None]*key[3]
    value=torch.ones_like(sign[:,0])
    answer=torch.zeros_like(value)
    for j in range(5):
        value=value*sign[:,j].roll(11*j,-1)
        answer=answer+value*end[:,j+1,None]
    return answer.reshape(*raw.shape[:-1],64)


def decide(bank,menu,goals,arm,floor,key):
    assert arm in c.ARMS
    q=menu
    alive=torch.ones(menu.shape[:2],dtype=torch.bool)
    amps=[];vec=[];choices=[];when=[];scores=[]
    for k in range(6):
        raw=lab.single(q,bank)
        h=raw[:,:,:64]
        amps.append(h.square().mean(2).sqrt())
        alive=alive&(amps[-1]>=.55)
        code=(3.*h).tanh()
        now=F.normalize(code,dim=2,eps=1.e-4)
        vec.append(now)
        scores.append((now@goals.transpose(1,2)).masked_fill(~alive[:,:,None],-2.))
        val,idx=torch.stack(scores,1).max(1)
        best,rank=val.sort(1,descending=True)
        active=(best[:,0]>=.7)&(best[:,0]-best[:,1]>=.1)
        choices.append(torch.where(active,rank[:,0]+1,0))
        use=1+idx.gather(1,rank[:,:1]).squeeze(1)
        when.append(torch.where(active,use,0))
        if arm=="advance":q=now
        elif arm=="sharper":q=F.normalize((6.*h).tanh(),dim=2,eps=1.e-4)
        else:
            word=restore(raw,floor,key)
            if arm=="shuffled":word=word.roll(17,-1)
            q=F.normalize(word if arm=="letter"else code+word,dim=2,eps=1.e-4)
    return (torch.stack(choices,2),torch.stack(when,2),fingerprint((torch.stack(scores),torch.stack(amps))),
               torch.stack(amps,2),torch.stack(vec,2))


def assess(bank,paths,surface):
    # Separate fresh, teacher-aligned probes starting from the exact input of each link.
    data=torch.stack([lab.code(surface,[path[k]for path in paths])[:,:,:64]/8. for k in (0,1)],1)
    raw=torch.stack([lab.single(u,bank)for u in data[:,:,:-1].unbind(2)],2)[...,:64]
    gold=data[:,:,1:]
    return gold,raw.square().mean(-1).sqrt(),F.cosine_similarity((3.*raw).tanh(),gold,dim=-1,eps=1.e-4)


def bits(g):
    result=(g.long()*(1<<torch.arange(g.size(-1)))).sum(-1)
    return result.tolist()


def audit(amp,v,gold):
    strength=amp[:,:,:gold.size(2)]
    align=(v[:,:,:gold.size(2)]*gold).sum(-1)
    return dict(power=bits(strength>=.55),fit=bits(align>=.7),
                strength=(strength*10000).round().long().tolist(),cosine=(align*10000).round().long().tolist())


def place(home,i):
    d=home/ROOT/str(i)
    assert d==d.resolve()and home.is_dir()and i in (1,2,3)
    assert not any((v/".git").exists()for v in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def guard(home,t):
    assert time.monotonic()-t<1800 and shutil.disk_usage(home).free>17*2**30
    assert sum(p.stat().st_size for p in (home/ROOT).rglob("*")if p.is_file())<512*2**20


@torch.no_grad()
def run(h,i,phase):
    start=time.monotonic()
    d=place(h,i)
    rev=phase=="repeat"
    assert c.seal()==DECK and phase in ("exam","repeat")
    def order(g):return g[::-1]if rev else g
    cfg=dict(seed=i,deck=DECK,files=code(),writer=studio.evidence(i,"mixed")["model"],engine=str(torch.__version__))
    dst=d/(phase+".json")
    if dst.exists():
        x=read(dst)
        assert x["proof"]["cfg"]==cfg and x["stamp"]==pin(x["proof"])
        if rev:assert x["proof"]==read(d/"exam.json")["proof"]
        return
    guard(h,start)
    orig,s=load_base(h,i)
    f=load(h,i,"keep",orig)[0]
    known=check_old(h,i,"keep",f,s)
    data={};cost={a:[]for a in c.ARMS}
    for v,d0,k in order(c.TESTS):
        group=c.block(v,d0,k)
        bank=base.deposit(s,f,[(e,None)for e,_,_ in group],"in")
        sig=fingerprint(bank)
        menu=lab.code(s,[a for _,a,_ in group])[:,:,:64]/8.
        goals=lab.code(s,[a for _,_,a in group])[:,:,:64]/8.
        out={};traces={}
        for a in order(c.ARMS):
            table={}
            for j in order((0,1)):
                init=menu.flip(1)if j else menu
                t=time.perf_counter_ns()
                y,at,receipt,amp,vec=decide(bank,init,goals,a,f,s.key)
                cost[a].append((time.perf_counter_ns()-t)//1000)
                if a=="advance":
                    old,tick,sig0=parent.compare(bank,init,goals,"advance")
                    assert sig0==receipt and torch.equal(y,old)and torch.equal(at,tick)
                if not j:traces[a]=(amp,vec)
                table[str(j)]=dict(choices=y.tolist(),times=at.tolist(),path=receipt)
                assert fingerprint(bank)==sig
            out[a]=table
        g,exact,alignment=assess(bank,[c.paths(e,m)for e,m,_ in group],s)
        for a in c.ARMS:out[a]["audit"]=audit(*traces[a],g)
        assert fingerprint(bank)==sig and fingerprint(f.state_dict())==known["model"]
        data[f"{v}_{d0}_{k}"]=dict(bank=sig,individual=bits((exact>=.55)&(alignment>=.7)),
                    direct=fingerprint((g,exact,alignment)),read=out)
        guard(h,start)
    proof=dict(cfg=cfg,source=known,results=data)
    if rev:assert proof==read(d/"exam.json")["proof"]
    save(dst,dict(proof=proof,stamp=pin(proof),timing=cost,seconds=time.monotonic()-start))
    print("WAYSTATION",i,phase,round(time.monotonic()-start,2),pin(proof)[:16],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for tag in sys.argv[3:]:run(Path(sys.argv[1]),int(tag),sys.argv[2])
