"""Freeze and replay TWINLAMP, then exchange associated final state components."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinlamp_fit as fit
from twinlamp_fit import c,m,torch,sha,pin,save,read,digest,F,B,ARMS,guard,DECK
from spotlight_run import integer

EVAL=ARMS


def code():
    return {**fit.code(),"twinlamp_run":sha(Path(__file__)),
            "spotlight_run":sha(Path(__file__).with_name("spotlight_run.py"))}


def packet(h,i,a,k):
    assert k in ("exam","repeat")and a in EVAL
    return fit.folder(h,i,a)/(k+".json")


def tell(w,role,number):
    best,top=w.topk(2)
    win=role.gather(1,top[:,:1]).flatten()
    inside=w*role.eq(number)
    return dict(winner=win.tolist(),first=integer(best[:,0]),second=integer(best[:,1]),
                mass=integer(inside.sum(1)),total=integer(w.sum(1)),strongest=integer(inside.amax(1)))


def grades(x,seen,visible,tags,swap):
    live,mem,g,r,d=seen
    individual=m.expanded(g,r)
    w=m.weight(individual,d)
    diff=(live-(x*w.unsqueeze(-1)).sum(1)/64).abs().amax(1)
    diff2=(mem-(x.unsqueeze(2)*individual.unsqueeze(-1)).sum(1)/64).abs().flatten(1).amax(1)
    assert diff.max()<2.e-6 and diff2.max()<2.e-6
    assert g[~visible].eq(0).all()and r[~visible].eq(1).all()
    selected=tags.eq(1)
    ideal=(x*selected.unsqueeze(-1)).sum(1)
    cos=F.cosine_similarity(live,ideal,dim=1)
    assert cos.isfinite().all()
    exchanged=m.weight(individual[swap],d[swap])
    assert torch.equal(exchanged,w[swap])
    assert torch.equal((mem[swap]*d[swap,:,None]).sum(1),live[swap])
    out=tell(w,tags,1)
    out.update(cosine=integer(cos),length=visible.sum(1).tolist(),delta=integer(torch.maximum(diff,diff2)),
               read0=integer(d[:,0]),read1=integer(d[:,1]),
               other=integer((w*tags.eq(2)).sum(1)),before=integer((g.sum(2)*selected).sum(1)))
    # Equal priority scores are compared only inside the paired, after-both panels.
    for name,alt in (("route",m.weight(individual,d[swap])),
                     ("fade",m.weight(individual[swap],d)),("joint",exchanged)):
        for key,v in tell(alt,tags,2).items():
            out[name+"_"+key]=v
        same=tell(alt,tags,1)
        for key in ("mass","strongest"):
            out[name+"_old_"+key]=same[key]
    return out


@torch.no_grad()
def single(home,i,arm,model,y,pool,tokens,labels,reverse):
    start=time.monotonic()
    paths={}
    order=list(range(0,len(tokens),B))
    ticks=ns=0
    full=c.deck()
    for j in (order[::-1]if reverse else order):
        ids=tokens[j:j+B]
        x=F.embedding(ids,pool)
        visible=ids.ge(8)
        t=time.perf_counter_ns()
        observed=m.inspect(model,x,visible,arm)
        ns+=time.perf_counter_ns()-t
        ticks+=int(visible.sum())
        mask=labels[j:j+B]
        take=torch.arange(len(x))
        for k in range(len(x)):
            if full[j+k][0] in c.POST:
                # Elective exchanges happen after the frozen free pass.
                q=full[j+k]
                p=full[j+(k^1)]
                assert p[:2]==q[:2]and p[3:]==q[3:][::-1]
                end=int(torch.nonzero(mask[k]>0)[-1,0])+1
                assert torch.equal(ids[k,:end],ids[k^1,:end])
                take[k]=k^1
        assert torch.equal(take[take],torch.arange(len(x)))
        if j==0:
            grades(x,observed,visible,mask.roll(1,1),take)
            assert all(torch.equal(a,b)for a,b in zip(observed,m.inspect(model,x,visible,arm),strict=True))
            rec=model.initial(2)
            for ix in range(ids.size(1)):
                use=visible[:2,ix:ix+1]
                out,rec,*_=model(x[:2,ix:ix+1],use,torch.zeros_like(use),rec,arm)
            assert (out[:,0]-observed[0][:2]).abs().max()<2.e-6
        outcome=grades(x,observed,visible,mask,take)
        live,mem,g,r,d=observed
        for k in range(len(x)):
            panel,group,prompt,_,_=full[j+k]
            values={name:v[k]if "_"not in name or panel in c.POST else -1 for name,v in outcome.items()}
            paths[j+k]=dict(seed=i,arm=arm,index=j+k,panel=panel,group=group,
                 case=pin(prompt),state=digest(live[k]),memory=digest(mem[k]),
                 write=digest(g[k]),hold=digest(r[k]),**values)
    assert digest(model.state_dict())==y["history"][-1]["net"]
    doc=dict(seed=i,arm=arm,deck=DECK,course=pin(y["cfg"]),read=y["mark"]["hash"],
             scripts=code(),ticks=ticks,data=[paths[k]for k in range(len(tokens))])
    stamp=pin(doc)
    if reverse:assert doc==read(packet(home,i,arm,"exam"))["proof"]
    phase="repeat"if reverse else"exam"
    file=packet(home,i,arm,phase)
    if file.exists():assert read(file)["proof"]==doc
    else:save(file,dict(proof=doc,stamp=stamp,seconds=time.monotonic()-start,forward_ns=ns))
    print("TWINLAMP",i,arm,phase,len(paths),stamp[:12],round(ns/1.e9,3),flush=True)


def run(h,out,i,phase):
    start=time.monotonic()
    guard(h,start)
    lex,pool,info=fit.surface(h,out,i)
    assert pin(c.deck())==DECK
    (ids,roles),receipt=fit.pack(lex,[r[2:]for r in c.deck()])
    assert receipt==fit.HELD
    reverse=phase=="repeat"
    for arm in (ARMS[::-1]if reverse else ARMS):
        model,_,final=fit.load(h,i,arm,info)
        single(h,i,arm,model,final,pool,ids,roles,reverse)
        guard(h,start)
    assert digest(pool)==info["surface"]


if __name__=="__main__":
    fit.ready()
    assert sys.argv[3]in ("exam","repeat")
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
