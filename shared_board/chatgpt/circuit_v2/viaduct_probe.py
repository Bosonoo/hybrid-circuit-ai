"""VIADUCT. All observations synthetic. Fixed-depth and supplied-contact rows are diagnostics."""
from pathlib import Path
import sys,time,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import viaduct_cases as c
import viaduct_counts as recount
from threader2_fit import studio,torch,sha,read,save,fingerprint,guard
from loom_cell import ADDR,COUNT,VALUE,BITS,F
from report import output


def version():
    return {k:sha(Path(__file__).with_name(k+".py"))for k in
            ("viaduct_cases","viaduct_probe","viaduct_counts","damask_fit","loom_cell","mixing_studio")}


def path(home,i):
    d=home/"v2viaduct27"/str(i)
    assert i in (1,2,3)and d==d.resolve()and not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def code(surface,lines):
    n,len0=len(lines),len(lines[0])
    assert all(len(a)==len0 for a in lines)
    return torch.stack([surface.word(w)[-VALUE:]for row in lines for w in row]).reshape(n,len0,VALUE)


def changes(surface,floor,b,style):
    if style=="ideal":
        keys=code(surface,[[w for w,v in pairs]for pairs,paths in b])[:,:,:ADDR]/math.sqrt(ADDR)
        vals=code(surface,[[v for w,v in pairs]for pairs,paths in b])
        for k in range(0,keys.size(1),4):
            a=keys[:,k:k+4]
            yield a,vals[:,k:k+4],torch.ones_like(a[:,:,:1]),None
    else:
        for observations in zip(*(c.prompts(pairs,style)for pairs,paths in b),strict=True):
            x=surface.lines(list(observations))
            a,p,*_=floor.activity(x)
            yield a,p@x[1],p.sum(-1,True),x


def update(floor,rows,mode):
    state=floor.initial(len(rows[0][0]))
    passes,rate=(1,1.)if mode=="one"else (4,.5)
    for key,value,p,seen in rows:
        start=state
        for _ in range(passes):
            residual=value-(key@state)*p
            state=(state+rate*(key.transpose(1,2)@residual)).clamp(-1.,1.)
        if mode=="one"and seen is not None:
            expected=floor(start,seen)[0]
            assert torch.equal(expected,state)
    assert state.isfinite().all()
    return state


def decode(floor,values):
    shape=values.shape[:-1]
    raw=values[...,ADDR:].reshape(-1,BITS)
    words=[]
    for packet in raw.split(512):
        logits=floor.spell(packet)
        assert logits.isfinite().all()and logits.size(-1)==4096
        best=logits.topk(2,1)
        words.append(torch.where(best.values[:,0]-best.values[:,1]>1.e-6,best.indices[:,0],-1))
    return torch.cat(words).view(*shape,COUNT)


def setup(surface,items):
    def expect(lines):
        return surface.desired([x for v in lines for x in v]).reshape(len(items),-1,COUNT)
    edges=[[u for u,v in links]for links,paths in items]
    values=[[v for u,v in links]for links,paths in items]
    first=[[route[0]for route in paths]for _,paths in items]
    destination=[[route[-1]for route in paths]for _,paths in items]
    return (code(surface,edges)[:,:,:ADDR]/math.sqrt(ADDR),expect(values),
            code(surface,first)[:,:,:ADDR]/math.sqrt(ADDR),expect(destination))


def success(current,words):
    return ((words==current)|(words==-100)).all(-1)


def single(keys,bank):
    # Match the original one-query GEMV arithmetic even for a paired request.
    return torch.stack([(key[:,None,:]@bank).squeeze(1)for key in keys.unbind(1)],1)


def read_chain(bank,floor,x,k):
    keys,target,start,goal=x
    edges=success(decode(floor,single(keys,bank)),target)
    q=start
    valid=torch.ones_like(q[:,:,0],dtype=torch.bool)
    depth=torch.zeros_like(valid,dtype=torch.long)
    attempts=torch.zeros_like(depth)
    tape=[]
    levels=[]
    reference=[]
    for step in range(1,7):
        raw=single(q,bank)
        if step<=2:reference.append(raw)
        header=raw[:,:,:ADDR]
        rms=header.square().mean(-1).sqrt()
        attempts+=valid
        valid=valid&(rms>=.55)
        depth+=valid
        data=(header*3.).tanh()if k=="sharp"else header
        q=torch.stack([F.normalize(z,dim=-1,eps=1.e-4)for z in data.unbind(1)],1)
        tape.append(torch.stack([decode(floor,z)for z in raw.unbind(1)],1))
        levels.append(rms)
    track=torch.stack(tape,2)
    if k=="normal":
        for t in range(2):
            check=floor.return_signal(bank,start[:,t],bank.new_zeros(len(bank),4))[1]
            for j in (0,1):
                rebuilt=torch.cat((bank.new_zeros(len(bank),ADDR),check[:,j].flatten(1)),1)
                assert torch.equal(check[:,j].flatten(1),reference[j][:,t,ADDR:])
                assert torch.equal(decode(floor,rebuilt),track[:,t,j])
    hits=success(track,goal[:,:,None,:])
    bits=(hits.long()*(1<<torch.arange(6))).sum(2)
    assert torch.all(attempts==(depth+1).clamp_max(6))
    return dict(hits=bits.tolist(),depths=depth.tolist(),links=edges.int().sum(1).tolist(),
                separate=fingerprint(edges),proof=fingerprint((track,torch.stack(levels,2),edges,bank)))


@torch.no_grad()
def run(home,i,back):
    start=time.monotonic()
    guard(home,start)
    assert c.digest()==recount.PIN
    actor=studio.load_model(home,i,"mixed")
    surface=actor.surface
    surface.mem={}
    identity=studio.evidence(i,"mixed")["model"]
    assert fingerprint(actor.net.state_dict())==identity
    floor=actor.net.floor
    vocab=sorted({w for p in (*c.STAGES,c.ENDS,c.ALIAS)for w in p})
    assert len(vocab)==torch.unique(code(surface,[vocab])[0,:,:ADDR],dim=0).size(0)
    results={}
    def order(a):return a[::-1]if back else a
    for depth in order(c.DEPTHS):
        b=c.block(depth)
        x=setup(surface,b)
        for v in order(c.STYLES):
            data=tuple(changes(surface,floor,b,v))
            for m in order(c.PULSES):
                state=update(floor,data,m)
                before=fingerprint(state)
                for k in order(c.KINDS):
                    results[f"{depth}_{v}_{m}_{k}"]=read_chain(state,floor,x,k)
                assert before==fingerprint(state)
        guard(home,start)
        print("VIADUCT",i,depth,round(time.monotonic()-start,2),flush=True)
    assert fingerprint(actor.net.state_dict())==identity
    r=dict(writer=identity,seed=i,decks=recount.PIN,source=version(),engine=str(torch.__version__),results=results)
    f=path(home,i)
    dest=f/("repeat.json"if back else "exam.json")
    if back:assert r==read(f/"exam.json")["proof"]
    if dest.exists():assert r==read(dest)["proof"]
    else:save(dest,dict(proof=r,mark=c.pin(r),seconds=time.monotonic()-start))


def report(home):
    items=[]
    runs=[]
    for i in (1,2,3):
        f=path(home,i)
        a,b=read(f/"exam.json"),read(f/"repeat.json")
        doc=a["proof"]
        assert doc==b["proof"]and a["mark"]==b["mark"]==c.pin(doc)
        assert doc["seed"]==i and doc["decks"]==recount.PIN and doc["source"]==version()
        assert doc["writer"]==studio.evidence(i,"mixed")["model"]
        for d in c.DEPTHS:
            for v in c.STYLES:
                for m in c.PULSES:
                    for k in c.KINDS:
                        tag=dict(seed=i,depth=d,style=v,deposit=m,header=k)
                        data=doc["results"][f"{d}_{v}_{m}_{k}"]
                        group=[]
                        for j in range(c.N):
                            scores=sum(data["hits"][2*j:2*j+2],[])
                            stops=sum(data["depths"][2*j:2*j+2],[])
                            x,y=data["links"][2*j:2*j+2]
                            group.append(dict(**tag,j=j,synthetic=int(j>=24),cut=j%d,first=x,other=y,
                                  **{"hits"+str(u):z for u,z in enumerate(scores)},
                                  **{"stop"+str(u):z for u,z in enumerate(stops)}))
                        items.extend(group)
                        runs.append(dict(**tag,writer=doc["writer"],exam=a["mark"],repeat=sha(f/"repeat.json"),
                             course=doc["decks"],proof=data["proof"],activation=data["separate"],
                             source=c.pin(doc["source"]),items=c.pin(group),
                             exam_ms=round(1e3*a["seconds"]),replay_ms=round(1e3*b["seconds"])))
    for k,v in dict(items=items,runs=runs,**recount.count(items,runs)).items():
        for j in range(0,len(v),432):output(f"viaduct_{k}_{j//432+1:03d}.csv",v[j:j+432])
    recount.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    if sys.argv[2]=="grade":report(home)
    else:
        assert sys.argv[2]in ("exam","repeat")
        for n in sys.argv[3:]:run(home,int(n),sys.argv[2]=="repeat")
