"""RAVEL. Examiner forks of exactly the HEMSTITCH state at the correction turn."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ravel_counts as audit
from hemstitch_read import torch,score,c,h,base,wire,spelling,LABELS,B,sha,params


def sites(j,block,turn):
    source=[]
    target=[]
    short=[]
    for k,((texts,answers),msg)in enumerate(zip(block,turn)):
        transfer=((j+k)//2)%2
        key=c.MARKER.findall(texts[1])[-1]if transfer else answers[1]
        goal=block[k|1][1][4 if transfer else 5]
        lead,=[x for x in (*c.far.LEAD,*c.NEW_LEADS)if x+", "in msg.lower()]
        start=msg.lower().index(lead+", ")
        compressed=c.far.cap(msg[:start]+msg[start+len(lead)+2:])
        for f in (msg,compressed):
            words=c.MARKER.findall(f)
            assert words.count(key)==words.count(goal)==1
        words=c.MARKER.findall(msg)
        source.append(words.index(key))
        target.append(words.index(goal))
        short.append(compressed)
    return source,target,short


def contrast(net,s,old,block,turn,j):
    seen=s.lines(turn)
    learned,route,response,_=net(old,seen)
    (keys,p,_,_),scores,_,extra=net.trace(seen)
    src,dst,short=sites(j,block,turn)
    r=torch.arange(B)
    used=p[r,src,dst]
    v=scores[r,src].clone()
    selected=v[r,dst].clone()
    v[r,dst]=-torch.inf
    margin=selected-v.logsumexp(1)
    scope=extra[r,src,0]
    sp=net.activity(s.lines(short))[1]
    ss=[c.MARKER.findall(m).index(c.MARKER.findall(t)[a])for m,t,a in zip(short,turn,src)]
    sd=[c.MARKER.findall(m).index(c.MARKER.findall(t)[a])for m,t,a in zip(short,turn,dst)]
    ifirm=sp[r,ss,sd]
    def deposit(t):
        inc=keys.transpose(1,2)@(t@seen[1]-(keys@old)*t.sum(-1,keepdim=True))
        return (old+inc).clamp(-1.,1.)
    assert torch.equal(learned,deposit(p))
    source=p.clone()
    source[r[::2],src[::2]]=0.
    mask=p.new_zeros(p.shape)
    mask[r[1::2],src[1::2],dst[1::2]]=1.
    branch=(r%2)[:,None,None].bool()
    banks=dict(actual=learned,hold=torch.where(branch,learned,old),
               source=deposit(source),reverse=torch.where(branch,old,learned),exact=deposit(mask))
    assert tuple(banks)==audit.MODES and torch.equal(old[::2],old[1::2])
    nums=torch.stack((used,ifirm,margin,scope),dim=1).double()
    assert torch.isfinite(nums).all()
    scaled=(nums*torch.tensor([1e9,1e9,1e6,1e6],dtype=torch.double)).round().long()
    return banks,route,response,scaled.tolist()


def mark(net,s,k,block,route,signal):
    assert torch.isfinite(route).all()
    top=route[:,:3].topk(2,1).values
    ok=(top[:,0]-top[:,1]>1.e-6)&(route[:,:3].argmax(1)==LABELS[k])
    if LABELS[k]==2:
        target=s.desired([example[1][k]for example in block])
        ok&=spelling(net,signal,target)[0]
    return ok.long()<<k


def examine(net,s,block,j):
    inputs=list(zip(*(row[0]for row in block)))
    memory=net.initial(B)
    mask=torch.zeros(B,dtype=torch.long)
    for k in range(3):
        memory,mode,trace,_=net(memory,s.lines(inputs[k]))
        mask+=mark(net,s,k,block,mode,trace)
    banks,mode,trace,nums=contrast(net,s,memory,block,inputs[3],j)
    mask+=mark(net,s,3,block,mode,trace)
    scores={}
    for mode,state in banks.items():
        result=mask.clone()
        for k in range(4,len(inputs)):
            updated,route,trace,_=net(state,s.lines(inputs[k]))
            result+=mark(net,s,k,block,route,trace)
            if k<7:state=updated
        scores[mode]=result.tolist()
    for t,(prob,short,odds,extra)in enumerate(nums):
        yield dict(j=j+t,prob=prob,short=short,logodds=odds,extra=extra,
                   **{name:x[t]for name,x in scores.items()})


@torch.no_grad()
def run(home,out):
    start=time.monotonic()
    def limits():
        assert time.monotonic()-start<3600 and shutil.disk_usage(out).free>17*2**30
    limits()
    rows=[]
    runs=[]
    score.verify()
    for i in (1,2,3):
        core,s=base.setup(home,i)
        deck={k:c.cases(i,k)for k in c.VIEWS}
        tag=c.pin(deck)
        assert tag==h.DATA[i-1][0]
        for a in c.ARMS:
            at=time.monotonic()
            net,ref=h.obtain(s,out,i,a)
            d=h.folder(out,i,a)
            main=h.read(d/"exam.json")
            assert main["proof"]["signature"]==params()
            assert sha(d/"step1024.pt")==ref["record"]["file"]==main["proof"]["model"]
            assert h.digest(net.state_dict())==main["proof"]["state"]
            results=[]
            for p,cases in deck.items():
                for j in range(0,len(cases),B):
                    results.extend(dict(seed=i,arm=a,panel=p,**u)
                                   for u in examine(net,s,cases[j:j+B],j))
                limits()
            assert h.digest(net.state_dict())==main["proof"]["state"]
            duration=round(time.monotonic()-at,2)
            rows.extend(results)
            runs.append(dict(seed=i,arm=a,deck=tag,parent=ref["record"]["file"],
                             sources=c.pin((sha(Path(__file__)),sha(Path(audit.__file__)),params())),
                             seconds=duration,receipt=score.proof(results)))
            print(i,a,"reproduced",len(results),duration,flush=True)
        assert wire.flat(core)==wire.PARENTS[i-1]
        del core,s
    limits()
    audit.save(rows,runs)
    audit.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run(*map(Path,sys.argv[1:]))
