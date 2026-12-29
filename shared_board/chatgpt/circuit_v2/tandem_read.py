"""TANDEM. Fresh histories, one continuing state and no training-only inputs in a visit."""
from pathlib import Path
import time,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tandem_train as train
from tandem_train import (methods,torch,place,read,save,guard,setup,sha,pin,ready,sites,
                           fingerprint,school,STEPS)
from forestage_trials import tests,seal,old
PANELS=("direct","reword","cancel")
SETS=("study","new")
LIMIT=128


def observations(kind,panel):
    assert panel in PANELS and kind in SETS
    return (tests if kind=="new"else old.play)(panel)


def config(cfg):
    return dict(fit=cfg,op=sha(Path(__file__)),original=old.seal(),additional=seal(),limit=LIMIT)


class Writer:
    def __init__(self,model,lex):
        self.model=model
        self.lex=lex
        self.mask=torch.tensor(lex.legal,dtype=torch.bool,device=model.embedding.weight.device)
        assert self.mask.shape==(4096,)and self.mask[:8].nonzero().flatten().tolist()==[3]
        self.ticks=0
        self.charged=0
        self.peak=0

    def step(self,symbol,active,state):
        value,x=methods.out(self.model,symbol,state,active)
        self.ticks+=len(symbol)
        if isinstance(self.model,methods.Causal):
            length=x[0].size(1)
            self.charged+=len(symbol)*length
            self.peak=max(self.peak,length)
        return value,x

    def speak(self,lines,state=None):
        # Feed a new message once. All padding is held and inactive.
        current=state
        prefix=[([0]if current is None else [])+[1,*self.lex.ids(s),3,2]for s in lines]
        width=max(map(len,prefix))
        x=torch.tensor([a+[-1]*(width-len(a))for a in prefix],device=self.mask.device)
        y=None
        for t in x.T:
            valid=t>=0
            z,current=self.step(t.clamp_min(0),valid,current)
            y=z if y is None else torch.where(valid[:,None],z,y)
        raw=[];spoken=[]
        live=torch.ones(len(x),device=self.mask.device,dtype=torch.bool)
        good=torch.tensor(True,device=self.mask.device)
        for j in range(LIMIT):
            good=good&y.isfinite().all()
            r=y.argmax(1)
            a=y.masked_fill(~self.mask,-torch.inf).argmax(1)
            raw.append(r.masked_fill(~live,-1))
            spoken.append(a.masked_fill(~live,-1))
            y,current=self.step(a,live,current)
            live=live&(a!=3)
            if not live.any():break
        assert good
        raw,spoken=[torch.stack(items,1).tolist()for items in (raw,spoken)]
        entries=[]
        for b,(r,a)in enumerate(zip(raw,spoken,strict=True)):
            n=sum(q>=0 for q in a)
            assert n>0 and (a[n-1]==3 or n==LIMIT)and 3 not in a[:n-1]
            assert all(k==-1 for k in a[n:]+r[n:])
            entries.append(dict(query=pin(lines[b]),proposed=r[:n],output=a[:n]))
        return entries,current


def guided(net,lex,i,course,reverse,watch):
    # Completely separate practice histories. With both sibling stories in the
    # training deck, measure how likely the first differing piece actually was.
    records={}
    steps=[n for n in range(1,STEPS+1)if sites.extra(n)]
    assert len(steps)==240
    order=lambda keys:list(keys)[::(-1 if reverse else 1)]
    for k in order(range(40)):
        source=[];notes=[]
        for j in steps[6*k:6*k+6]:
            a,b=sites.batch(i,j,course)[2:4]
            t,u=lex.pieces(a[1])[0],lex.pieces(b[1])[0]
            n=next(q for q,(x,y)in enumerate(zip(t,u))if x!=y)
            for branch,m,v,w in ((0,a,t,u),(1,b,u,t)):
                history=lex.package(m[:2])[0]
                assert history[-len(v):]==v
                prefix=history[:len(history)-len(v)+n]
                source.append(prefix)
                notes.append((j,branch,n,v[n],w[n]))
        width=max(map(len,source))
        grid=torch.tensor([v+[0]*(width-len(v))for v in source],device=net.embedding.weight.device)
        h,_=net.sense(grid)
        hidden=torch.stack([y[len(v)-1]for y,v in zip(h,source,strict=True)])
        p=methods.F.linear(hidden,net.embedding.weight).log_softmax(1).cpu()
        assert p.isfinite().all()
        for row,pr,(j,b,n,t,u)in zip(p,source,notes,strict=True):
            records[j,b]=dict(step=j,branch=b,prefix=pin(pr),shared=n,first=int(row.argmax()==t),
                    paired=int(row[t]>row[u]),tied=int(row[t]==row[u]),
                    logp=round(1.e6*float(row[t])),alternative=round(1.e6*float(row[u])))
        if k%5==0:watch()
    return [records[j,b]for j in steps for b in (0,1)]


@torch.no_grad()
def run(home,i,course,family,mode):
    assert mode in ("exam","repeat")
    start=time.monotonic()
    temps=[]
    def watch():temps.append(guard(home,start,20*2**20))
    watch()
    d=place(home,i,course,family)
    dest=d/(mode+".json")
    assert dest.resolve()==dest
    reverse=mode=="repeat"
    net,lex,fit=ready(home,i,course,family)
    who=fit["tape"][-1]["model"]
    cfg=config(fit["cfg"])
    if dest.exists():
        z=read(dest)
        assert z["stamp"]==pin(z["proof"])and z["proof"]["cfg"]==cfg and z["proof"]["model"]==who
        if reverse:assert z["proof"]==read(d/"exam.json")["proof"]
        return
    author=Writer(net,lex)
    output={}
    order=lambda keys:list(keys)[::(-1 if reverse else 1)]
    for kind in order(SETS):
        for j in order((0,1)):
            select=slice(12*j,12*j+12)
            lines=[r["start"]for r in observations(kind,"direct")[select]]
            base,carry=author.speak(lines)
            assert all(base[k]==base[k-k%4]for k in range(12))
            before=fingerprint(carry)
            branches={}
            for p in order(PANELS):
                group=observations(kind,p)[select]
                assert [r["start"]for r in group]==lines
                reply,present=author.speak([r["ask"]for r in group],carry)
                mid=fingerprint(present)
                final,end=author.speak([r["later"]for r in group],present)
                assert fingerprint(carry)==before and fingerprint(present)==mid
                branches[p]=dict(ask=reply,after=mid,later=final,end=fingerprint(end))
                del present,end
                watch()
            output[kind+str(j)]=dict(base=base,state=before,branches=branches)
            print("TANDEM",i,course,family,mode,kind,j,author.ticks,round(time.monotonic()-start,2),flush=True)
    reports=guided(net,lex,i,course,reverse,watch)
    assert who==fingerprint(net.state_dict())
    proof=dict(cfg=cfg,model=who,data=output,guided=reports,ticks=author.ticks,offdiag=author.charged,
               longest=author.peak)
    if reverse:assert proof==read(d/"exam.json")["proof"]
    watch()
    save(dest,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-start,
                   peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("TANDEM complete",i,course,family,mode,pin(proof),flush=True)


if __name__=="__main__":
    setup()
    home=Path(sys.argv[1])
    i,c,f=sys.argv[3].split("/")
    run(home,int(i),c,f,sys.argv[2])
