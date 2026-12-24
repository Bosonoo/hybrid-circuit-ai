"""RINGREAD. Separate the two kinds of carried activity in a three-tick rule test."""
from pathlib import Path
import sys,time,torch,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import grover_run as r
from grover_run import c
from test_ringread_public import maps,MASKS,parts,conditions,layouts,SEED


def site(home,i,a):
    assert a in c.MODES and i in (1,2,3)
    return home/f"v2ringread{i}"/a


def split(state,gru):
    return (state[0],)if gru else (*state[0],*state[1])


def combine(v,gru):
    return v[0][None]if gru else ((v[0],v[1]),(v[2],v[3]))


def code(z):
    top=z.topk(2,dim=-1)
    ok=(top.values[:,0]-top.values[:,1])>1.e-6
    return c.code(torch.where(ok,top.indices[:,0],c.N).tolist())


def profile(z,labels,order,ignore):
    # order maps seat identity to location. The correct seat becomes offset zero.
    index=torch.tensor(order)
    target=index[labels]
    ids=(target[:,None]+torch.arange(int(ignore),23))%23
    logits=z.double().gather(1,index.argsort()[ids])
    logits=logits-logits.mean(1,keepdim=True)
    power=logits.square().sum().item()
    if power<=0:return -1.
    return float(logits.mean(0).square().sum()*len(z)/power)


@torch.no_grad()
def probe(net,config,group,j,expected,back):
    x,y=group
    net.eval()
    z,_=net(x)
    assert code(z)==expected
    _,state=net(x[:,:2])
    gru=config["model"]=="gru"
    stack=split(state,gru)
    live=x[:,2:]
    same,_=net(live,combine(stack,gru))
    gap=(z-same).abs().max().item()
    assert code(same)==expected
    feature=dict(gap=gap)
    for name,order in layouts().items():
        for ignore in (False,True):
            feature[name+("_wrong"if ignore else "_all")]=profile(z,y,order,ignore)
    rows=[]
    for kind,key in (reversed(conditions(gru))if back else conditions(gru)):
        donor=maps(kind)
        idx=torch.tensor([j if a<0 else a for j,a in enumerate(donor)],dtype=torch.long)
        selected=parts(key,gru)
        def switch(v,k):
            if k not in selected:return v
            if kind=="sham":return v.flip(0).flip(0)
            if kind=="reset":return torch.zeros_like(v)
            return v[idx]
        state=combine([switch(v,k)for k,v in enumerate(stack)],gru)
        logits,tail=net(live,state)
        assert torch.isfinite(logits).all()
        ans=code(logits)
        if kind in ("normal","sham"):assert torch.equal(same,logits)
        if key=="all"and kind in ("place","command"):
            assert ans==code(same[idx])
        rows.append(dict(kind=kind,mask=key,choices=ans,digest=r.digest((logits,tail))))
    rows.sort(key=lambda v:(v["kind"],v["mask"]))
    return feature,rows


def run(home,i,a,phase):
    assert shutil.disk_usage(home).free>17*2**30
    t0=time.monotonic()
    base=r.site(home,i,a)
    fit=r.read(base/"fit.json")
    end=r.read(base/"check.json")
    cfg,net,opt,xs,ys=r.make(i,a)
    assert cfg==fit["config"]==end["config"]and end["original"]==r.sha(base/"fit.json")
    assert end["result"]==c.measure(fit["curve"],end["exam"]["reserved"])
    d=site(home,i,a)
    d.mkdir(exist_ok=True,parents=True)
    dest=d/(phase+".json")
    source={k:r.sha(Path(__file__).with_name(k+".py"))for k in ("ringread_run","test_ringread_public")}
    if dest.exists():
        assert r.read(dest)["proof"]["code"]==source
        return
    back=phase=="repeat"
    data=[]
    for j in (reversed(r.SAVES)if back else r.SAVES):
        trace=r.restore(base,cfg,net,opt,j)
        row=fit["curve"][j//25]
        assert trace["curve"][-1]==row and r.same(net,xs,ys,j,row)
        v,z=probe(net,cfg,(xs[1],ys[1]),j,row["monitor_answers"],back)
        data.append(dict(step=j,model=row["model"],features=v,rows=z))
    data.sort(key=lambda v:v["step"])
    proof=dict(seed=i,arm=a,learner=cfg["model"],finish=r.sha(base/"check.json"),code=source,
               aligned=c.seal(layouts()),samples=data)
    if back:assert r.read(d/"exam.json")["proof"]==proof
    r.save(dest,dict(proof=proof,seconds=time.monotonic()-t0))
    print("RINGREAD",i,a,phase,data[-1]["features"],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert sys.argv[2]in ("exam","repeat")
    for z in sys.argv[3:]:
        i,a=z.split("/")
        run(Path(sys.argv[1]),int(i),a,sys.argv[2])
