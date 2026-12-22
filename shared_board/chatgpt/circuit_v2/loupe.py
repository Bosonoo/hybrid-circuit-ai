"""LOUPE. Disentangle mistaken contacts from losses after mixing. Frozen shadow controls."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import underline_run as u
from underline_run import r,c,cell,db,fore,digest,signature,put,read

MODES=("ordinary","square","four","hard","examiner")


def folder(h,a,i,k):
    return h/("v2loupe"+k+a+str(i))


def spec(p):
    assert read(p/"restart.json")==dict(result=digest(p/"study.json"),verified=1)
    return dict(fit=digest(p/"restart.json"),paper=digest(p/"study.json"),lock=c.lock(),
           file=digest(Path(__file__)),arms=list(u.ARMS),controls=list(MODES))


def combine(shares,letters,gold):
    # Evaluate sensitivity at the same total voltage. The last entry alone sees a label.
    n,w=shares.shape
    assert letters.shape[:2]==(n,w)
    peak,order=shares.topk(2)
    tie=peak[:,0]-peak[:,1]<=1e-6
    total=shares.sum(1,keepdim=True)
    assert (total>0.).all()
    def scale(b):
        return b/b.sum(1,keepdim=True).clamp_min(1.e-30)*total
    def one(x):
        return torch.zeros_like(shares).scatter(1,x[:,None],1.)*total
    coeff=(shares,scale(shares.square()),scale(shares**4),
           one(order[:,0])*~tie[:,None],one(gold))
    return [torch.bmm(a[:,None],letters).view(n,cell.DIGITS,cell.LINES) for a in coeff]


def view(net,sample,target):
    pair,q,y,sh=sample
    state=net.load_pair(pair,cell.phase("signed",sh))
    assert u.correct(pair,y,target)
    before=state.clone()
    out=net.hear(state,q)
    assert torch.equal(before,state)
    n=len(y)
    b=out.evidence
    leaders=b.topk(2)
    w=leaders.values
    f=leaders.indices[:,0].view(n,6)
    ties=w[:,0]-w[:,1]<=1.e-6
    pos=target.flatten()
    mass=b.gather(1,pos[:,None])
    level=b.sum(1)
    bank=state[:,None,:,cell.KEY:].expand(n,6,-1,-1).flatten(0,1)
    vols=combine(b,bank,pos)
    assert torch.equal(vols[0],out.value)
    keys=target[:,None,:]
    marked=f[:,:,None].eq(keys)
    first=f.eq(target)&~ties.view_as(f)
    pairmate=f.eq(target.roll(3,1))
    count=1+(b>mass+1.e-6).sum(1)
    same=f.div(cell.SPAN,rounding_mode="floor")==target.div(cell.SPAN,rounding_mode="floor")
    fixed=target.div(cell.SPAN,rounding_mode="floor")
    source=b.view(n,6,2,cell.SPAN).sum(-1)
    trace=dict(top=first,opposite=pairmate,rank=count.reshape(n,6),tie=ties.view_as(f),
      same=same,outside=~marked.any(2),slot=f,correct_slot=target,other=(~first)&marked.any(2)&same,
      side=(source[:,:,0]-source[:,:,1]).mul(1-2*fixed).gt(1.e-6),
      mass=(mass.flatten()/level*1000000).round().long().view(n,6))
    for key,v in zip(MODES,vols):
        trace[key]=cell.outcome(net,out._replace(value=v),y)[0]
    assert trace["examiner"].all()
    assert torch.equal(trace["hard"],first)
    return trace


def total(data):
    w={k:torch.tensor(t) for k,t in data.items()}
    exact=w["ordinary"].bool()
    top=w["top"].bool()
    prior=exact.reshape(64,-1).all(1)
    check=int((~top&~exact).sum())
    summary=dict(n=exact.numel(),side=int(w["side"].sum()),peak=int(top.sum()),missed_first=check,
             missed_late=int((top&~exact).sum()),recovered=int((~top&exact).sum()),
             tie=int(w["tie"].sum()),top_three=int((w["rank"]<=3).sum()),nontarget=int(w["outside"].sum()),
             other=int(w["other"].sum()),opposite=int(w["opposite"].sum()))
    changes={}
    for arm in MODES:
        use=w[arm].bool()
        all12=use.reshape(64,-1).all(1)
        changes[arm]=dict(words=int(use.sum()),pairs=int(all12.sum()),repair=int((use&~exact).sum()),
            spoil=int((~use&exact).sum()),gained=int((all12&~prior).sum()),lost=int((~all12&prior).sum()))
    return dict(summary=summary,changes=changes)


def examine(net,batch,where,before):
    traces=[]
    for ids in torch.arange(len(where)).split(8):
        traces.append(view(net,r.take(batch,ids),where[ids]))
    rows={k:torch.cat([z[k] for z in traces]).int().tolist() for k in traces[0]}
    assert rows["ordinary"]==before["exact"] and rows["side"]==before["side"]
    return rows


def recommend(items):
    def ok(arm):
        for k in c.PANELS:
            x=items[k]["changes"][arm]
            if k=="regular":
                if x["lost"]>2:
                    return 0
            elif x["spoil"]>5 or x["gained"]-x["lost"]<5:
                return 0
        return 1
    return {arm:ok(arm) for arm in ("square","four","hard")}


@torch.inference_mode()
def run(h,a,i,k,restart):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src=u.folder(h,a,i,k)
    p=folder(h,a,i,k)
    cfg=spec(src)
    parent=read(src/"settings.json")
    assert parent==u.config(read(r.folder(h,a,i,k)/"settings.json"),db.restart(u.revised.folder(h,a,i,k)))
    q=fore.folder(h,a,i,"open")
    ref=read(q/"settings.json")
    assert ref==fore.design(h,a,i,"open")
    reader,port,light,tiles=fore.optic.writer(h,a,i,"open",ref)
    pins=cell.Pins(reader.net.embedding.weight,port)
    del reader
    nets={m:r.restored(src,parent,m) for m in c.ARMS}
    nets["frozen"]=db.fit(h,a,i,k,pins,ref)["joint"]
    p.mkdir(exist_ok=True)
    put(p/"settings.json",cfg,restart)
    stats={m:{} for m in nets}
    hashes={}
    for panel in c.PANELS:
        deck=c.build(panel)
        data=r.prepare(pins,deck)
        positions=torch.tensor([c.labels(x) for x in deck])
        q=src/(panel+"_pairs.json")
        assert digest(q)==read(src/"study.json")["pairs"][panel]
        previous=read(q)["records"]
        records={}
        for arm,net in nets.items():
            records[arm]=examine(net,data,positions,previous[arm])
            stats[arm][panel]=total(records[arm])
        g=stats["guided"][panel]
        print(panel,g["summary"],g["changes"]["hard"],flush=True)
        hashes[panel]=put(p/(panel+".json"),dict(input=digest(q),records=records),restart)
    result=put(p/"result.json",dict(settings=signature(cfg),summary=stats,panels=hashes,
                   enough={arm:recommend(x) for arm,x in stats.items()}),restart)
    if restart:
        put(p/"restart.json",dict(result=result,verified=1))


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],"--restart" in sys.argv)
