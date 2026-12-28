"""TWINLAMPR. Check BOTH alternatives in each individual state and separate deposit vs attenuation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from twinlampr_access import (torch,fit,c,pin,F,B,m,np,time,guard,DECK,digest,rows,buckets,
                                witness,passes,output,S)


def stat(x):
    return round(S*float(x))


@torch.no_grad()
def examine(home,root,i):
    start=time.monotonic()
    guard(home,start)
    lex,pool,info=fit.surface(home,root,i)
    model,_,trained=fit.load(home,i,"guide",info)
    records={(r["index"],r["time"]):r for r in rows("access","twinlampr")if r["seed"]==i}
    deck=c.deck()
    (ids,roles),sig=fit.pack(lex,[v[2:]for v in deck])
    assert pin(deck)==DECK and sig==fit.HELD
    data=[]
    for j in range(0,len(ids),B):
        if not any(q[0]in c.POST for q in deck[j:j+B]):continue
        tokens=ids[j:j+B]
        z,bank,g,r,d=m.inspect(model,F.embedding(tokens,pool),tokens.ge(8),"split")
        for b in range(len(z)):
            ix=j+b
            panel,group,query,_,_=deck[ix]
            if panel not in c.POST:continue
            mask=roles[ix].numpy()
            run=np.flatnonzero(mask)
            lo=np.flatnonzero(mask==mask[run[0]])
            hi=np.flatnonzero(mask==mask[run[-1]])
            k,t=lo[-1]+1,hi[-1]+1
            assert k<=hi[0]and np.array_equal(run,np.r_[lo,hi])
            here=d[b].double().numpy()
            other=d[b^1].double().numpy()
            g0=g[b,lo,0].sum().item()
            kept=m.expanded(g[b:b+1,:k],r[b:b+1,:k])[0,lo,0].sum().item()
            min_r=float(r[b,k:t,0].min())
            for tag,end in (("before",t),("after",tokens.shape[1])):
                p=records[ix,tag]
                mass=m.expanded(g[b:b+1,:end],r[b:b+1,:end])[0].double().numpy()
                assert p["case"]==pin(query)and p["contacts"]==digest(torch.from_numpy(mass))
                target=mask[:end]==1
                rival=mask[:end]==2
                assert p["native"]==passes(mass,target,here)
                assert p["swap"]==passes(mass,rival,other)
                alt=witness(mass,rival)
                possible=witness(mass,rival,0.)
                assert alt is None or possible is not None
                data.append(dict(seed=i,panel=panel,index=ix,time=tag,case=p["case"],
                      own=p["robust"],rival=int(alt is not None),
                      dual=p["robust"]*int(alt is not None),loose=p["possible"]*int(possible is not None),
                      fixed=p["pure"]*passes(mass,rival,np.eye(2)[1-p["slot"]]),
                      actual=p["native"]*p["swap"],new=stat(g0),own_end=stat(kept),
                      first=stat(mass[lo,0].sum()),second=stat(mass[hi,1].sum()),
                      minimum=stat(min_r),contacts=p["contacts"]))
        guard(home,start)
    assert len(data)==len(records)==1152 and digest(model.state_dict())==trained["history"][-1]["net"]
    return data


def summarize(data):
    out=[]
    for (i,p,t),u in buckets(data,"seed","panel","time").items():
        assert len(u)==192 and len(set(r["index"]for r in u))==192
        if t=="before":assert all(a["contacts"]==b["contacts"]for a,b in zip(u[::2],u[1::2]))
        assert all(x["dual"]<=x["loose"]and x["first"]<=x["own_end"]+500 for x in u)
        out.append(dict(seed=i,panel=p,time=t,
                    **{k:sum(r[k]for r in u)for k in ("own","rival","dual","loose","fixed","actual")},
                    **{k:round(sum(r[k]for r in u)/len(u))for k in ("new","own_end","first","second","minimum")}))
    return out


if __name__=="__main__":
    if len(sys.argv)>1:
        fit.ready()
        home,root=map(Path,sys.argv[1:3])
        data=[r for i in range(1,4)for r in examine(home,root,i)]
        for j in range(0,len(data),320):
            output(f"twinlampr_capacity_{j//320+1:03d}.csv",data[j:j+320])
        output("twinlampr_same_001.csv",summarize(data))
    data=list(rows("capacity","twinlampr"))
    assert summarize(data)==list(rows("same","twinlampr"))
    for r in summarize(data):
        if r["panel"]=="after":print("same",*r.values())
