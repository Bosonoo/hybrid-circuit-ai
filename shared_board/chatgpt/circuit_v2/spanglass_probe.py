"""SPANGLASS. Exchange bounded read currents after checking every frozen deposit."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fullspan_run as reference
from fullspan_run import (fit,first,prior,packet,pin,F,exam,B,c,m,digest,torch,read,
                          save,guard,sha,Current,grades)
from bascule_probe import score,opportunity,witness,test,strict,np,passes

ARMS=("full",*fit.ARMS)
ROOT="v2spanglass28"


def path(h,i,phase):
    assert i in (1,2,3) and phase in ("exam","repeat")
    p=h/ROOT/(phase+str(i)+".json")
    assert p.resolve()==p and not any((q/".git").exists()for q in p.parents)
    return p


def parameters(h,i,a,source):
    key=a+"_quick"
    x,y=(read(packet(h,i,key,k))for k in ("exam","repeat"))
    proof=x["proof"]
    assert proof==y["proof"]and x["stamp"]==y["stamp"]==pin(proof)
    assert proof["scripts"]==reference.code() and proof["deck"]==reference.DECK
    base,_,r=(first if a=="full"else fit).load(h,i,a,source)
    assert proof["read"]==r["mark"]["hash"]and proof["course"]==pin(r["cfg"])
    assert digest(base.state_dict())==r["history"][-1]["net"]
    return base,proof


def snapshot(a,cell,proof,add,ids,roles,pool,rev):
    cuts=(0,len(c.deck()),len(ids))
    batches=[(u,min(u+B,y))for x,y in zip(cuts,cuts[1:])for u in range(x,y,B)]
    assert proof["reader"]==digest(add.state_dict())
    model=Current(cell,add).eval()
    kept={}
    for u,v in (batches[::-1]if rev else batches):
        x=F.embedding(ids[u:v],pool)
        mask=ids[u:v]>=8
        z,mem,g,r,d=m.inspect(model,x,mask,"split")
        outcome=grades(x,(z,mem,g,r,d),mask,roles[u:v],torch.arange(len(x)))
        for j,row in enumerate(proof["data"][u:v]):
            assert row["arm"]==a+"_quick" and row["index"]==u+j
            assert all(row[k]==t[j]for k,t in outcome.items()if "_"not in k)
            assert all(digest(t[j])==row[key]for key,t in
                       (("memory",mem),("state",z),("write",g),("hold",r)))
        kept[u]=m.expanded(g,r),g,d
    return tuple(map(torch.cat,zip(*(kept[j]for j in sorted(kept)),strict=True)))


def geometry(w,g,r):
    target=r==1
    if not target.any():
        assert not r.any()
        return dict(cert=0,possible=0,axis=0,unit=0,side=0,clear=0,hold=0,all=0,first_target=0,ceiling=0)
    both=r!=0
    first=int(r[both][0]==1)
    _,cert,possible,axis=opportunity(w,target)
    unit=passes(w,target,[first,1-first])
    silence=w*both[:,None]
    def test0(val):return int(witness(val,target,0.)is not None)
    return dict(cert=cert,possible=possible,axis=axis,unit=unit,
            side=passes(w,target,[1-first,first]),clear=test0(silence),hold=test0(g),
            all=test0(g*both[:,None]),first_target=first,ceiling=round(1.e8*w[target].sum(-1).max()))


@torch.no_grad()
def run(h,src,i,phase):
    begin=time.monotonic()
    guard(h,begin)
    lex,pool,profile=fit.surface(h,src,i)
    cases=exam()
    (tokens,labels),_=fit.pack(lex,[row[2:]for row in cases])
    models={a:parameters(h,i,a,profile)for a in ARMS}
    cell,base=models["full"]
    meta=dict(**profile,body=digest(cell.state_dict()),origin=base["read"])
    add,_,_=prior.restore(h,i,"quick_true",meta)
    rev=phase=="repeat"
    info={a:snapshot(a,*models[a],add=add,ids=tokens,roles=labels,pool=pool,rev=rev)
          for a in (ARMS[::-1]if rev else ARMS)}
    assert digest(pool)==profile["surface"]
    records={}
    for a in info:
        w,g,d=info[a]
        assert w.shape==g.shape==(*tokens.shape,2)
        assert d.shape==(len(tokens),2)
        trials={t:score(w,labels,info[t][-1],1)for t in ARMS}
        backwards=score(w,labels,d.flip(1),1)
        q=models[a][1]["data"]
        current=[]
        for j,case in enumerate(cases):
            p=case[0]
            ref=q[j]
            assert ref["panel"]==p and pin(case[2])==ref["case"]
            measure=geometry(w[j].double().numpy(),g[j].double().numpy(),labels[j].numpy())
            result={b:trials[b][j]for b in ARMS}
            assert result[a]==strict(ref)
            if case[3]and (any(result.values())or backwards[j]):assert measure["possible"],(a,i,p,j)
            current.append(dict(seed=i,arm=a,index=j,panel=p,group=case[1],case=ref["case"],
                 actual=result[a],flip=backwards[j],goal=int(bool(case[3])),
                 weights=digest(w[j]),read=digest(d[j]),**measure,**result))
        records[a]=current
        guard(h,begin)
        print("SPANGLASS",phase,i,a,len(current),pin(current)[:12],round(time.monotonic()-begin,1),flush=True)
    data=[r for a in ARMS for r in records[a]]
    proof=dict(seed=i,parent=[pin(models[a][1])for a in ARMS],table=data,
               sources={name:sha(Path(__file__).with_name(name+".py"))for name in
                        ("spanglass_probe","bascule_probe","twinlampr_access","fullspan_run","pivot_counts")})
    if rev:assert proof==read(path(h,i,"exam"))["proof"]
    loc=path(h,i,phase)
    loc.parent.mkdir(exist_ok=True)
    if loc.exists():assert proof==read(loc)["proof"]
    else:save(loc,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-begin))
    assert sum(f.stat().st_size for f in loc.parent.iterdir())<2**30
    guard(h,begin)


if __name__=="__main__":
    fit.ready()
    test()
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
