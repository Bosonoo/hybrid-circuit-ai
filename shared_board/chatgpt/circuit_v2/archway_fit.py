"""ARCHWAY. One controlled current in the existing mixer. CPU training only."""
from pathlib import Path
import sys,time,random,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
from farthread_fit import checkpoint,snapshot,read,save,fingerprint,sha,studio
import archway_cases as w
import archway_cell as cell
from archway_cell import Gate,PARAMETERS,FAMILIES as ARMS,torch,F
from threader_cases import pin

import marquetry_fit as parent
import viaductr_fit as base

LESSONS=("1367f03b8bfbcf96d116b1b9810a07c80dda4cd872a8d69d912382ae4c78b18c",
         "49b5a3a0c126964a29c1006ba53bd1436cc8f9909d69536171945b7ba6b4acc3",
         "8c8253902c0e109522d098c9621dfcb67bebfd678bd636820aed2ae53ee44eca")
DECK="cd6cd417ca8cea7618ea3d449ee4dcb018500184b175836769dc468f0bcd9f91"


def code():
    return {**base.files(),**parent.code(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
            ("archway_fit","archway_cases","archway_cell")}}


def path(home,i,arm=None):
    assert i in (1,2,3)and home.is_dir()and arm in (None,*ARMS,"parent")
    d=home/"v2archway27"/str(i)/(arm or "")
    assert d==d.resolve()and not any((a/".git").exists()for a in (d,*d.parents))
    return d


def guard(home,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(home).free>=17*2**30


def stream(i):
    r=random.Random(1967031+73*i)
    return [at for _ in range(w.STEPS//w.COUNT)for at in r.sample(range(w.COUNT),w.COUNT)]


@torch.no_grad()
def book(floor,s,accounts):
    # No recorded question or later line can change a previous update.
    bank=floor.initial(len(accounts))
    history=[bank]
    for pos in range(max(map(len,accounts))):
        active=torch.tensor([pos<len(lines)for lines in accounts])
        x=s.lines([lines[pos]if pos<len(lines)else "pad"for lines in accounts])
        a,p,*_=floor.activity(x)
        after=cell.write(bank,a,p,x[1])
        bank=torch.where(active[:,None,None],after,bank)
        history.append(bank)
    return history


@torch.no_grad()
def make(floor,s,encoder,rows):
    facts,source,d,questions=zip(*rows,strict=True)
    history=book(floor,s,facts)
    bank=history[-1]
    lines,y,z=zip(*(entry for four in questions for entry in four),strict=True)
    before=bank.repeat_interleave(4,0)
    for index,(messages,_,_,q)in enumerate(rows):
        if q[2][0]in messages:
            before[4*index+2]=history[messages.index(q[2][0])][index]
    seen=s.lines(lines)
    addr=floor.activity(seen)[0]
    obs=cell.sense(encoder,cell.m.observe(seen,addr,before),seen[2])
    assert len(lines)==w.PER and obs[2].all(0)[0]and not obs[0].requires_grad
    # The strongest diagnostic here is explicit supervision. It may be wrong if
    # the actual bank has already made the wrong deposit. Keep these cases.
    absent=[]
    for j,messages in enumerate(facts):
        nouns=set(w.WORD.findall(" ".join(messages)))
        absent.append([a for a in w.s.EDUCATION if a not in nouns][j])
    letters=base.lab.code(s,[[q]for q in (*source,*absent)])[:,0,:cell.ADDR]/8.
    assert torch.allclose(letters[:len(rows)],addr[torch.arange(0,len(y),4),torch.tensor(z[::4])])
    raw=cell.chain(bank.repeat(2,1,1),letters,4)
    probes=cell.features(raw)
    depth=torch.tensor((*d,*([0]*len(d))))[:,None]
    where=torch.arange(4)[None,:]
    return obs,torch.tensor(y),torch.tensor(z),probes,(where<depth).float(),where<=depth


def source(home,i,a,layer,s):
    encoder,old=parent.load(home,i,cell.PRE[a])
    work=[w.study(i,t)for t in range(w.COUNT)]
    program=stream(i)
    assert pin(work)==LESSONS[i-1]and len(program)==w.STEPS
    enc=fingerprint(encoder.state_dict())
    pre=fingerprint(layer.state_dict())
    packed=[make(layer,s,encoder,t)for t in work]
    assert enc==fingerprint(encoder.state_dict())and pre==fingerprint(layer.state_dict())
    return packed,dict(writer=studio.evidence(i,"mixed")["model"],code=code(),practice=pin(work),
              test=DECK,order=pin(program),steps=w.STEPS,batch=w.PER,lr=.004,clip=1,
              engine=str(torch.__version__),i=i,view=fingerprint(s.body),payload=fingerprint(packed),
              floor=pre,encoder=enc,previous=old["mark"])


def update(model,opt,data):
    obs,y,z,probe,yes,mask=data
    opt.zero_grad(set_to_none=True)
    action,site=model(obs)
    quality=model.quality(probe)
    act=F.cross_entropy(action,y)
    focus=F.cross_entropy(site,z,ignore_index=-1)
    end=F.binary_cross_entropy_with_logits(quality[mask],yes[mask])
    loss=act+focus+end
    assert loss.isfinite()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(loss=float(loss.detach()),norm=float(norm),ok=int((action.argmax(1)==y).sum()),
                seen=int(obs[2].sum()),padded=obs[2].numel(),addresses=int((site.argmax(1)==z).sum()),
                active=int(z.ge(0).sum()),checks=int(mask.sum()),ends=int((((quality>0)==yes)&mask).sum()))


def fit(home,i,a,phase,packet,source):
    assert a in ARMS and phase in ("pre","fit")
    start=time.monotonic()
    guard(home,start)
    d=path(home,i,a)
    d.mkdir(exist_ok=True,parents=True)
    assert phase in ("pre","fit")
    dest=d/(phase+".json")
    seed=1649549+i*3251
    torch.manual_seed(seed)
    model=Gate(a)
    cfg=dict(source,seed=seed,arm=a,added=PARAMETERS[a],first=fingerprint(model.state_dict()))
    opt=torch.optim.Adam(model.parameters(),lr=.004,foreach=False)
    early=phase=="pre"
    if dest.exists():
        obj=read(dest)
        assert obj["cfg"]==cfg
        checkpoint(d,100 if early else w.STEPS,cfg,obj["mark"])
        return
    order=stream(i)
    trace=[]
    if not early:
        pre=read(d/"pre.json")
        assert pre["cfg"]==cfg and len(pre["rows"])==110
        saved=checkpoint(d,100,cfg,pre["mark"])
        model.load_state_dict(saved["net"],strict=True)
        opt.load_state_dict(saved["opt"])
        trace.extend(pre["rows"][:100])
        assert saved["log"]==pin(trace)
    for j in range(len(trace)+1,111 if early else w.STEPS+1):
        record=update(model,opt,packet[order[j-1]])
        record.update(j=j,index=order[j-1])
        if j in (1,100,w.STEPS)or 101<=j<=110 or j%128==0:
            record.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()))
            guard(home,start)
        if not early and 101<=j<=110:assert record==pre["rows"][j-1]
        trace.append(record)
        if j in (100,w.STEPS):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,net=model.state_dict(),opt=opt.state_dict(),log=pin(trace)))
    guard(home,start)
    elapsed=time.monotonic()-start
    save(dest,dict(cfg=cfg,mark=mark,rows=trace,replay=0 if early else 10,seconds=elapsed))
    print("ARCHWAY",i,a,phase,len(trace),round(trace[-1]["loss"],5),round(elapsed,3),flush=True)


def load(home,i,arm,device="cpu"):
    d=path(home,i,arm)
    pre,end=[read(d/f"{x}.json")for x in ("pre","fit")]
    cfg=end["cfg"]
    assert cfg==pre["cfg"]and cfg["arm"]==arm and cfg["i"]==i
    assert cfg["code"]==code()and cfg["added"]==PARAMETERS[arm]and end["replay"]==10
    assert cfg["writer"]==studio.evidence(i,"mixed")["model"]and cfg["practice"]==LESSONS[i-1]
    assert cfg["order"]==pin(stream(i))and cfg["steps"]==w.STEPS
    assert cfg["engine"].split("+")[0]==str(torch.__version__).split("+")[0]
    assert len(end["rows"])==w.STEPS and len(pre["rows"])==110 and pre["rows"]==end["rows"][:110]
    for f,j in ((pre,100),(end,w.STEPS)):
        r=checkpoint(d,j,cfg,f["mark"])
        assert r["log"]==pin(f["rows"][:j])and fingerprint(r["net"])==f["rows"][j-1]["model"]
    model=Gate(arm)
    model.load_state_dict(r["net"],strict=True)
    return model.eval().requires_grad_(False).to(device),end


def phase(home,i,key,arms=ARMS):
    start=time.monotonic()
    assert w.manifest()==DECK
    old,s=base.load_base(home,i)
    layer=base.load(home,i,"keep",old)[0]
    for a in arms:
        packet,first=source(home,i,a,layer,s)
        fit(home,i,a,key,packet,first)
        del packet
    guard(home,start)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for tag in sys.argv[3:]:
        bits=tag.split("/")
        assert len(bits)in (1,2)
        phase(Path(sys.argv[1]),int(bits[0]),sys.argv[2],bits[1:]or ARMS)
