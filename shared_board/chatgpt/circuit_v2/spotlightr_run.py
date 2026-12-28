"""SPOTLIGHTR. Freeze coefficients, close all teaching channels and read the trace."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import spotlightr_fit as fit
from spotlightr_fit import c,m,torch,sha,pin,read,save,digest,F,B,ARMS,guard,DECK
EVAL=(*ARMS,"uniform","mix_fixed","cross_fixed")


def code():return {**fit.code(),"spotlightr_run":sha(Path(__file__))}


def source(a):
    return ARMS[0]if a=="uniform"else a.replace("fixed","share")


def mode(a):return "both"if a.endswith("_share")else a.split("_")[-1]


def packet(h,i,a,k):
    assert k in ("exam","repeat")and a in EVAL
    return fit.folder(h,i,source(a))/(a+"_"+k+".json")


def integer(t):
    return (t.double()*1.e8).round().long().tolist()


def grades(x,now,g,r,mask,role,centre):
    # The observer is called only after the last word. It has no return path.
    w=m.expanded(g,r)
    assert g[~mask].eq(0).all()and r[~mask].eq(1).all()
    diff=(now-(x*w.unsqueeze(-1)).sum(1)/64).abs().amax(1)
    assert diff.max()<2.e-6 and w.shape==role.shape==mask.shape
    best,top=w.topk(2)
    win=role.gather(1,top[:,:1]).flatten()
    selected=role.eq(1)
    ideal=(x*selected.unsqueeze(-1)).sum(1)
    cos=F.cosine_similarity(now,ideal,dim=1)
    rival=(x*role.eq(2).unsqueeze(-1)).sum(1)
    compete=cos-F.cosine_similarity(now,rival,dim=1)
    centred=64*now-w.sum(1,keepdim=True)*centre
    truth=ideal-selected.sum(1,keepdim=True)*centre
    other=rival-role.eq(2).sum(1,keepdim=True)*centre
    gap=F.cosine_similarity(centred,truth,dim=1)-F.cosine_similarity(centred,other,dim=1)
    assert cos.isfinite().all()and compete.isfinite().all()and gap.isfinite().all()
    return dict(winner=win.tolist(),first=integer(best[:,0]),second=integer(best[:,1]),
      mass=integer((w*selected).sum(1)),total=integer(w.sum(1)),other=integer((w*(role==2)).sum(1)),
      strongest=integer((w*selected).amax(1)),start=integer((g*selected).sum(1)),
      opposed=integer((g*(role==2)).sum(1)),prior=integer(g.sum(1)),
      cosine=integer(cos),rival=integer(compete),centred=integer(gap),length=mask.sum(1).tolist(),delta=integer(diff))


@torch.no_grad()
def single(home,i,a,layer,proof,pool,tokens,labels,centre,backward):
    t=time.monotonic()
    order=list(range(0,len(tokens),B))
    paths={}
    for j in (order[::-1]if backward else order):
        ids=tokens[j:j+B]
        x=F.embedding(ids,pool)
        visible=ids.ge(8)
        observed=m.inspect(layer,x,visible,mode(a))
        if j==0:
            # Present only the actual piece stream. Mutate the grading side and
            # verify the actual signals remain bitwise identical.
            grades(x,*observed,visible,labels[j:j+B].roll(1,1),centre)
            assert all(torch.equal(t,u)for t,u in zip(observed,m.inspect(layer,x,visible,mode(a))))
            rec=layer.initial(2)
            for k in range(x.size(1)):
                word=visible[:2,k:k+1]
                y,rec,extra,keep=layer(x[:2,k:k+1],word,torch.zeros_like(word),rec,mode(a))
            assert (rec[-1]-observed[0][:2]).abs().max()<2.e-5
        outcome=grades(x,*observed,visible,labels[j:j+B],centre)
        for k in range(len(x)):
            panel,group,prompt,_,_=c.deck()[j+k]
            state,g,r=observed
            paths[j+k]=dict(seed=i,arm=a,index=j+k,panel=panel,group=group,
                case=pin(prompt),state=digest(state[k]),write=digest(g[k]),hold=digest(r[k]),
                **{name:values[k]for name,values in outcome.items()})
    assert digest(layer.state_dict())==proof["history"][-1]["net"]
    doc=dict(seed=i,arm=a,deck=DECK,course=pin(proof["cfg"]),read=proof["mark"]["hash"],centre=digest(centre),
             scripts=code(),data=[paths[t]for t in range(len(tokens))])
    stamp=pin(doc)
    if backward:assert doc==read(packet(home,i,a,"exam"))["proof"]
    kind="repeat"if backward else"exam"
    out=packet(home,i,a,kind)
    if out.exists():assert read(out)["proof"]==doc
    else:save(out,dict(proof=doc,stamp=stamp,seconds=time.monotonic()-t))
    print("SPOTLIGHTR",i,a,kind,len(paths),stamp[:12],flush=True)


def run(h,out,i,phase):
    t=time.monotonic()
    guard(h,t)
    lex,pool,info=fit.surface(h,out,i)
    assert pin(c.deck())==DECK
    (ids,roles),receipt=fit.pack(lex,[r[2:]for r in c.deck()])
    assert receipt==fit.HELD
    (train,r),_=fit.pack(lex,c.curriculum(i,"mix"))
    centre=F.embedding(train[r.eq(1)],pool).double().mean(0).float()
    layers={k:fit.load(h,i,k,info)for k in ARMS}
    back=phase=="repeat"
    for a in EVAL[::-1]if back else EVAL:
        model,_,result=layers[source(a)]
        single(h,i,a,model,result,pool,ids,roles,centre,back)
        guard(h,t)
    assert digest(pool)==info["surface"]


if __name__=="__main__":
    fit.ready()
    assert sys.argv[3]in ("exam","repeat")
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
