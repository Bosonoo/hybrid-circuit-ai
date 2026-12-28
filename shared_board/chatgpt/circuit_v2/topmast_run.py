"""TOPMAST. Measure whether a current word points to a strong stored association."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import keelson_run as old
import latchkey_cell as strength
from keelson_run import (pa,src,torch,read,save,sha,fingerprint,rows,order,decode,yes,pin,
                          plan,deck,SCENES,step,key,source)
ROOT="v2topmast28"
ARMS=("natural","soft","gate","bank","register","scramble","support")


def folder(h,i):
    d=h/ROOT/str(i)
    assert i in (1,2,3)and h.is_dir()and d.resolve()==d and not any((q/".git").exists()for q in d.parents)
    return d


def versions():
    return dict(source=pin(old.versions()),prior=sha(Path(old.__file__)),support=sha(Path(strength.__file__)),
                run=sha(Path(__file__).resolve()))


def support(key,reg):
    q=torch.linalg.solve(torch.eye(64,device=reg.device,dtype=reg.dtype)+4.*reg,key.transpose(1,2))
    v=(key*(key-q.transpose(1,2))).sum(-1)
    assert v.isfinite().all()and v.amin()>-.0001 and v.amax()<1.0001
    return v


def treated(f,bundle,seen,base,record,a):
    bank,_,reg=bundle
    x=key(seen)
    valid=seen[2]
    y=record[1][0]
    zero=reg.new_zeros(len(bank))
    if a=="natural":return y,zero,zero
    assert a in ARMS
    q=record[2][2]
    score=24.*(x@q[:,:,None]).squeeze(-1)
    live=record[5][0][:,3:5].sum(1)
    gate=torch.ones_like(live)if a=="soft"else live
    if a not in ("soft","gate"):
        if a=="bank":raw=strength.resonance(x,bank)
        else:raw=support(x,reg.roll((17,17),(1,2))if a=="scramble"else reg)
        alert=strength.offset(raw)
        confidence=(alert*valid).amax(1)/16.
        gate=gate*confidence
        score=alert if a=="support"else score+alert
    weights=score.masked_fill(~valid,-24.e4).softmax(1)
    value=(weights[:,None]@seen[1]).squeeze(1)
    sig=src.cell.apply(f,bank,value)
    z=y.clone()
    g=(1.-record[-1][5][:,0])*gate
    z[:,5:]+=g[:,None,None]*(sig[:,5:]-base[:,5:])
    assert torch.equal(z[:,:5],y[:,:5])
    assert torch.isfinite(z).all()and g.min()>=0 and g.max()<=1.00001
    return z,g,weights.amax(1)


def branch(stack,bundle,seen,record,reverse):
    f,layer,s,_=stack
    values={}
    base=src.cell.inherited.contact(f,layer,bundle[0],seen,bundle[1],"both")[1][0]
    for a in order(ARMS,reverse):
        z,g,w=treated(f,bundle,seen,base,record,a)
        if a=="soft":
            test,_,_=old.sharpen(stack,bundle[0],bundle[1],seen,record)
            assert torch.equal(test[0],z)
        values[a]=(decode(s,z),g,w)
    return values



def lab(stack,p,j,ref,reverse):
    f,layer,s,reader=stack
    group=deck()[j:j+12]
    lines,roles=zip(*(plan(t,p)for t in group),strict=True)
    start,other=zip(*roles,strict=True)
    features=[s.lines(list(chord))for chord in zip(*lines,strict=True)]
    question=s.lines([t[7]for t in group])
    b=f.initial(12)
    live=(b,src.cell.inherited.empty(b),b.new_zeros(12,64,64))
    def call(state,x):
        record,reg,detail=step(f,layer,reader,state[0],x,state[1],state[2],"register")
        return record,(record[0],record[3],reg)
    for text in features[:-1]:
        _,live=call(live,text)
    assert fingerprint(live)==ref["state"]and fingerprint(live[:2])==ref["anchor"]
    first,post=call(live,features[-1])
    before=fingerprint(post)
    assert fingerprint(post[:2])==ref["after"]
    later,done=call(post,question)
    assert fingerprint(done[:2])==ref["final"]
    earlier=branch(stack,live,features[-1],first,reverse)
    following=branch(stack,post,question,later,reverse)
    assert fingerprint(post)==before and fingerprint(done[:2])==ref["final"]
    assert [pin(r)for r in earlier["natural"][0].tolist()]==[u["answer"]for u in ref["examples"]]
    out=[]
    # Reference words are available only here in the evaluator.
    for a in ARMS:
        left,lg,lw=earlier[a]
        right,rg,rw=following[a]
        initial=yes(s,left,start).all(1)
        final=yes(s,right,other)[:,2]
        change=left.ne(earlier["natural"][0]).reshape(len(left),-1).any(1)
        for n,original in enumerate(ref["examples"]):
            if a=="natural":
                assert int(initial[n])==original["internal"]and int(final[n])==original["later"]
            out.append(dict(panel=p,j=n+j,arm=a,initial=int(initial[n]),later=int(final[n]),
                strict=int(initial[n]and final[n]),changed=int(change[n]),answer=pin(left[n].tolist()),
                follow=pin(right[n].tolist()),first_gain=round(float(lg[n])*1.e6),
                last_gain=round(float(rg[n])*1.e6),first_peak=round(float(lw[n])*1.e6),
                last_peak=round(float(rw[n])*1.e6)))
    return out


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")
    d=folder(h,i)
    d.mkdir(parents=True,exist_ok=True)
    begin=time.monotonic()
    def guard():
        assert time.monotonic()-begin<2400 and shutil.disk_usage(h).free>=17*2**30
        assert sum(f.stat().st_size for f in d.parent.rglob("*")if f.is_file())<320*2**20
    guard()
    rev=phase=="repeat"
    src0=source(h,i)
    cfg=dict(seed=i,reference=pin(src0),code=versions(),model=src0["cfg"]["model"],engine=str(torch.__version__))
    dst=d/(phase+".json")
    if dst.exists():
        found=read(dst)
        assert found["stamp"]==pin(found["proof"])and found["proof"]["cfg"]==cfg
        if rev:assert found["proof"]==read(d/"exam.json")["proof"]
        return
    core,meta=pa.old.source(h,out,i)
    model,_=pa.update.load(h,i,"full_range",core[-1])
    assert pin(meta)==src0["cfg"]["source"]and fingerprint(model.state_dict())==cfg["model"]
    tasks=[(p,j)for p in SCENES for j in range(48,96,12)]
    reference=dict(zip(tasks,src0["data"],strict=True))
    results={}
    for p,j in order(tasks,rev):
        results[p,j]=lab((*core[:-1],model),p,j,reference[p,j]["cases"]["register"],rev)
        if len(results)%35==0:
            guard()
            print("TOPMAST",i,phase,len(results),round(time.monotonic()-begin,1),flush=True)
    proof=dict(cfg=cfg,data=[r for k in tasks for r in results[k]])
    if rev:assert proof==read(d/"exam.json")["proof"]
    guard()
    save(dst,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-begin))


if __name__=="__main__":
    pa.fit.setup()
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
