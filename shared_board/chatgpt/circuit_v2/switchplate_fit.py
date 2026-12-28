"""SWITCHPLATE. Three curricula on the existing word contacts, no author tuning."""
from pathlib import Path
import sys,time,shutil,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from farthread_fit import checkpoint,snapshot,read,save,fingerprint,sha
from loom_counts import rows
import keystone_train as parent
import threader2_fit as port
import switchplate_cell as cell
import switchplate_cases as c
from switchplate_cases import STEPS,pin,DECK,world
from switchplate_cell import Contact,TOTAL,ARMS,torch,F

ROOT="v2switchplate28"
PINS=(
 ("422ef9d21292ce6ab16d7636bf7d9c2ff53b7f4cf471770973c39a9d4672c61c","eb4d10ca8f77c4e52f9af35899e2372f25bb9245dcc5befd7a9427c5fc4ec689"),
 ("ff63f0ace58d29acebf43fe48294399e49ee65e392244e7709d1bb3c31532f05","f6da5877bf4bd572f241b93d3f39397c8f849c3f8a9731fcefbbda9a550e815c"),
 ("19ec9876195cb2c14ab2424bc01133f3cc4b67cd9b92339c728992aaa3305b60","7e192c8b42826f13470f758a8c08e0d5ef3ee5257dfa8217db05ebe108f10b95"))


def code():
    return {**parent.code(),**port.code(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
            ("switchplate_fit","switchplate_cell","switchplate_cases","foundry_world","foundry_cases",
             "foundry_audit","stagecall_cases","bookcloth_cell")}}


def place(h,i,a=None):
    assert h==h.resolve()and h.is_dir()and i in (1,2,3)and a in (None,*ARMS)
    p=h/ROOT/str(i)/(a or "")
    assert p.resolve()==p and not any((q/".git").exists()for q in (p,*p.parents))
    return p


def check(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(f.stat().st_size for f in (h/ROOT).rglob("*")if f.is_file())<512*2**20


@torch.no_grad()
def source(h,out,i):
    net,_,s,base=parent.ready(h,out,i,"before","cpu")
    gate,early=port.load(h,i,"rc","cpu")
    before,=[r for r in rows("writers","keystone")if r["seed"]==i and r["arm"]=="before"]
    cmp,=[r for r in rows("fits","threader2")if r["seed"]==i and r["arm"]=="rc"]
    assert before["last"]==base["last"]and before["learned"]==base["model"]
    assert cmp["model"]==fingerprint(gate.state_dict())and cmp["final"]==early["mark"]["file"]
    assert fingerprint(s.body)==early["cfg"]["view"]
    assert not any(p.requires_grad for p in net.parameters())and not any(p.requires_grad for p in gate.parameters())
    s.mem={}
    note=dict(core=base["model"],view=fingerprint(s.body),spelling=fingerprint(s.book),
              floor=fingerprint(net.floor.state_dict()),threader=cmp["model"])
    return net.floor,gate,s,note


def make(s,batch):
    seen=s.lines([z[0]for z in batch])
    n,t=seen[2].shape
    action,site,query=(torch.tensor([v[k]for v in batch])for k in (1,2,3))
    edges=torch.full((n,t),t)
    for b,row in enumerate(batch):
        for u,v in row[-1]:edges[b,u]=v
    return seen,action,site,query,edges


def step(model,opt,data,guide):
    seen,tag,site,focus,edge=data
    t=edge.size(1)
    opt.zero_grad(set_to_none=True)
    route,start,links,support,_=model(seen)
    ask=site>=0
    case=F.cross_entropy(route,tag,reduction="none")
    usual=tag==0
    express=(case[usual].mean()+case[~usual].mean())*.5
    goal=-support[ask,site[ask]].clamp_min(1.e-12).log()
    target=goal.mean()if len(goal)else goal.sum()
    local=F.cross_entropy(start[ask],focus[ask],reduction="sum")/ask.sum().clamp_min(1)
    where=seen[2]
    deposits=edge< t
    true=deposits&where
    ignored=~deposits&where
    log=F.cross_entropy(links.transpose(1,2),edge,reduction="none")
    write=.5*(log[true].mean()+log[ignored].mean())
    loss=express+target+float(guide)*.5*(local+write)
    assert loss.isfinite()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(loss=float(loss.detach()),norm=float(norm),n=len(tag),open=int(route.argmax(1).eq(tag).sum()),
             valid=int(where.sum()),pad=where.numel(),live=int(ask.sum()),posted=int(true.sum()),
             query=int((start.argmax(1)==focus).sum()),linked=int((links.argmax(2)==edge)[true].sum()),
             choice=int((support.argmax(1)==site).sum()),seen=float(target.detach()))


def train(h,i,arm,phase,s,note):
    assert arm in ARMS and phase in ("pre","fit")
    begin=time.monotonic()
    d=place(h,i,arm)
    d.mkdir(exist_ok=True,parents=True)
    target=d/(phase+".json")
    seed=285371+i*4021
    torch.manual_seed(seed)
    model=Contact()
    cfg=dict(i=i,arm=arm,seed=seed,first=fingerprint(model.state_dict()),teacher=int(arm=="guide"),
             practice=PINS[i-1][int(arm!="steady")],steps=STEPS,deck=DECK,lr=.003,extra=TOTAL,
             engine=str(torch.__version__),source=note,code=code())
    opt=torch.optim.Adam(model.parameters(),lr=cfg["lr"],foreach=False)
    early=phase=="pre"
    if target.exists():
        old=read(target)
        assert old["cfg"]==cfg
        checkpoint(d,100 if early else STEPS,cfg,old["mark"])
        return
    log=[]
    if not early:
        pre=read(d/"pre.json")
        assert pre["cfg"]==cfg and len(pre["rows"])==110
        u=checkpoint(d,100,cfg,pre["mark"])
        model.load_state_dict(u["net"],strict=True)
        opt.load_state_dict(u["opt"])
        log=pre["rows"][:100]
        assert pin(log)==u["log"]
    for j in range(len(log)+1,111 if early else STEPS+1):
        cases=c.sample(i,j,arm)
        result=step(model,opt,make(s,cases),arm=="guide")
        result.update(j=j,examples=pin(cases))
        if j in (1,STEPS)or 100<=j<=110 or j%80==0:
            result.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()))
            check(h,begin)
        if not early and j<=110:assert result==pre["rows"][j-1]
        log.append(result)
        if j in (100,STEPS):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,log=pin(log),net=model.state_dict(),opt=opt.state_dict()))
    if not early:
        digest=hashlib.sha256("".join(z["examples"]for z in log).encode("ascii")).hexdigest()
        assert digest==cfg["practice"] and sum(v["live"]for v in log)==2240
    check(h,begin)
    elapsed=time.monotonic()-begin
    save(target,dict(cfg=cfg,mark=mark,rows=log,replay=0 if early else 10,seconds=elapsed))
    print("SWITCHPLATE",i,arm,phase,len(log),sum(v["choice"]for v in log[-80:]),
          sum(v["live"]for v in log[-80:]),round(elapsed,2),flush=True)


def load(h,i,a,device="cpu"):
    d=place(h,i,a)
    pre,end=(read(d/(q+".json"))for q in ("pre","fit"))
    cfg=end["cfg"]
    assert cfg==pre["cfg"]and cfg["arm"]==a and cfg["i"]==i and cfg["code"]==code()
    assert cfg["steps"]==STEPS and cfg["practice"]==PINS[i-1][int(a!="steady")]
    assert cfg["extra"]==TOTAL and end["replay"]==10 and cfg["deck"]==DECK
    assert cfg["engine"].split("+")[0]==str(torch.__version__).split("+")[0]
    assert len(pre["rows"])==110 and len(end["rows"])==STEPS and pre["rows"]==end["rows"][:110]
    for item,k in ((pre,100),(end,STEPS)):
        u=checkpoint(d,k,cfg,item["mark"])
        assert u["log"]==pin(item["rows"][:k])and fingerprint(u["net"])==item["rows"][k-1]["model"]
    model=Contact()
    model.load_state_dict(u["net"],strict=True)
    return model.eval().requires_grad_(False).to(device),end


def setup():
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


if __name__=="__main__":
    setup()
    h,out=map(Path,sys.argv[1:3])
    phase=sys.argv[3]
    for tag in sys.argv[4:]:
        i=int(tag)
        check(h,time.monotonic())
        assert world.validate()==DECK
        _,__,s,note=source(h,out,i)
        for arm in ARMS:train(h,i,arm,phase,s,note)
