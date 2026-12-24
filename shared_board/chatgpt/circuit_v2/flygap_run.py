"""FLYGAP. Expose the lexical time constant without changing the trained models."""
from pathlib import Path
import random,sys,json,time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flytaler_exam as prior
from flytaler_exam import c,d,old,lib,train,seal

CLOCKS=("ordinary","quiet","hold","both","slow")
PANELS=("fresh","broken","after","burst","blocked")
MODES=dict(slots=("hard","cross"),tied=("hard",))
CHECK="burst"


def script():
    return dict(base=prior.code(),self=seal(Path(__file__).read_bytes()))


def folder(h,i,a):
    assert i in (1,2,3) and a in MODES
    return h/f"v2flygap{i}"/a


def source(h,i,a):
    p=prior.site(h,i,a,"joint")
    x,y=[json.loads((p/(name+".json")).read_bytes())["proof"]for name in ("exam","replay")]
    assert x==y and x["seed"]==i and x["code"]==prior.code()and x["arm"]==a and x["course"]=="joint"
    return x,seal((p/"replay.json").read_bytes())


class Lexical:
    """The private history and contacts to be scored are never arguments."""
    def __init__(self,model,clock):
        self.width=model.width
        self.model=model
        self.clock=clock
        assert clock in CLOCKS

    def flow(self,x,start=None):
        model=self.model
        if self.clock in ("ordinary","quiet"):
            z,h=model.flow(x,start)
        else:
            u=model.sense(x)
            t,b=x.shape
            state=u.new_zeros((b*6,self.width))if start is None else start.reshape(b*6,self.width)
            hist=[]
            for q in u.reshape(t,b*6,c.EYE).unbind():
                if model.arm=="rc":
                    k,v=model.cell(torch.cat((q,state),-1)).chunk(2,-1)
                    nxt=state+k.sigmoid()*(v.tanh()-state)
                else:nxt=model.cell(q,state)
                pause=q.abs().sum(-1,keepdim=True)==0
                wait=state+.25*(nxt-state)if self.clock=="slow"else state
                state=torch.where(pause,wait,nxt)
                hist.append(state)
            state=torch.stack(hist).view(t,b,6,self.width)
            y=model.output(state)
            z=torch.cat([y[...,0],y[...,1],y[...,2:].mean(-2)],-1)
            h=state.flatten(2)
        if self.clock in ("quiet","both","slow"):
            neutral=z.new_full((16,),-1)
            neutral[-1]=1
            z=torch.where(x[...,None]==0,neutral,z)
        return z,h


def blocks(panel):
    assert panel in PANELS
    if panel in PANELS[:2]:
        yield from d.blocks(panel)
        return
    for j,(x,w,y,e,p) in enumerate(d.blocks("blind"if panel=="blocked"else"fresh")):
        assert torch.equal(p,p[:,:1].expand_as(p))
        # Same lexical sequence. Only the examiner changes the silent schedule.
        r=random.Random(630791+j)
        L,b=x.shape
        assert (x[-1]==0).all()and (x[:-1]!=0).all()
        gaps=[0]*L
        first=0
        for z in p[:,0].tolist()+[L-2]:
            at=z+1 if panel=="after"else r.randrange(first,z+1)
            gaps[at]+=5
            first=z+1
        assert sum(gaps)==70
        idx=torch.arange(L)+torch.tensor(gaps).cumsum(0)
        a=x.new_zeros((L+70,b))
        v=w.new_zeros((L+70,b,16))
        v[...,15]=1
        a[idx]=x
        v[idx]=w
        assert torch.equal(a[idx],x)and torch.equal(v[idx],w)
        assert (a==0).sum().item()==71*b
        twins=a.reshape(L+70,4,2,6)
        assert ((twins[:,:,0]!=twins[:,:,1]).sum(0)==(0 if panel=="blocked"else 2)).all()
        yield a,v,y,idx[e],idx[p]


def verify():
    fresh=next(blocks("fresh"))
    for n in PANELS:
        x,w,y,e,p=next(blocks(n))
        assert torch.equal(y,fresh[2])
        assert (x[p,torch.arange(48)]==old.d.W["."]).all()
        assert (e[-1]==len(x)-1).all()
        assert ((x==0).sum(0)==(1 if n=="fresh"else 71)).all()
        for rand in (False,True):
            z=x.clone()
            if rand:z[old.CUT:]=z[old.CUT:].flip(0)
            for k in c.READERS:
                model=c.Reader(1,k)
                hs={}
                for name in CLOCKS:
                    reader=Lexical(model,name)
                    a,b=reader.flow(z)
                    hs[name]=b
                    if name in ("both","quiet","slow"):
                        silence=c.contacts(a)[z==0]
                        assert silence[:,-1].all()and not silence[:,:-1].any()
                    if name in ("both","hold"):
                        past=torch.cat([torch.zeros_like(b[:1]),b[:-1]])
                        assert torch.equal(past[z==0],b[z==0])
                    if name in ("ordinary","quiet"):assert torch.equal(hs["ordinary"],b)
                    if name=="both":assert torch.equal(hs["hold"],b)
                    if rand:
                        preds,hidden=reader.flow(x)
                        assert torch.equal(a[:old.CUT],preds[:old.CUT])
                        assert torch.equal(b[:old.CUT],hidden[:old.CUT])
    print("FLYGAP",len(PANELS),len(CLOCKS),"blind alignment, label isolation, silence, causality OK")


@torch.no_grad()
def run(h,i,a,again):
    start=time.monotonic()
    parent,ref=source(h,i,a)
    reader={k:train.load(h,i,k,"joint")[0]for k in c.READERS}
    holder,m,_=old.history.load(h,i,a)
    def unchanged():
        assert lib.digest(holder)==m["last"]==parent["relay"]
        assert {k:lib.digest(v)for k,v in reader.items()}==parent["readers"]
    unchanged()
    root=folder(h,i,a)
    root.mkdir(parents=True,exist_ok=True)
    path=root/"exam.json"
    assert path.exists()==again and not(root/"replay.json").exists()
    proof=dict(seed=i,arm=a,source=ref,relay=parent["relay"],readers=parent["readers"],
               code=script(),views={})
    if again:base=json.loads(path.read_bytes())["proof"]
    order=-1 if again else 1
    for panel in PANELS[::order]:
        for j,obs in enumerate(blocks(panel)):
            for mode in MODES[a][::order]:
                k="gru"if mode=="cross"else c.OWN[a]
                for clock in CLOCKS[::order]:
                    key="_".join((mode,clock,panel))
                    at=root/(mode+"_"+clock+".npy")if j==0 and panel==CHECK else None
                    rec=old.block(obs,Lexical(reader[k],clock),holder,mode,at,again)
                    if panel in PANELS[:2]and clock=="ordinary":
                        assert rec==parent["views"][panel+"_"+mode][j]
                    proof["views"].setdefault(key,[]).append(rec)
                    if again:assert rec==base["views"][key][j]
        print("FLYGAP",i,a,panel,round(time.monotonic()-start,2),flush=True)
    if again:assert proof==base
    unchanged()
    lib.save(root/"replay.json"if again else path,dict(proof=proof,seconds=time.monotonic()-start))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home,i,arm=Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    if arm=="check":
        with torch.no_grad():verify()
    else:
        cmd=sys.argv[4]
        assert cmd in ("exam","replay")
        run(home,i,arm,cmd=="replay")
