"""TRACEQUERY. Frozen examiner controls on the exact question paths in INQUIRY."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inquiry_run as main
import inquiry_transfer as transfer
from inquiry_run import task,MODES,r,cell,read,put,signature,digest

METHODS=("unchanged","side","other","teacher","reverse","both")
FILES=("tracequery_run","inquiry_transfer",*main.CODE)


def folder(h,a,i,k):
    return h/("v2tracequery"+k+a+str(i))


def config(h,a,i,k):
    p=main.folder(h,a,i,k)
    cfg=main.config(h,a,i,k)
    assert read(p/"settings.json")==cfg
    assert read(p/"restart.json")==dict(result=digest(p/"result.json"),matched=1)
    return dict(actor=a,seed=i,kind=k,parent=digest(p/"restart.json"),original=cfg["original"],
                methods=list(METHODS),course=task.lock(),files=main.probe.desk.files(FILES))


def topic(net,q):
    x=net.signals(q)
    z=torch.cat((x[:,0],x.max(1).values,x.sum(1)/q[:,:,-1:].sum(1).clamp_min(1.)),-1)
    return net.topic(z).tanh()


def optics(pins,groups):
    return torch.stack([pins.encode(cell.ascii_light(w)).x for row in groups for w in row])


def compare(net,pins,mode):
    x=topic(net,optics(pins,task.UNSEEN))
    y=topic(net,optics(pins,task.u.ASK)).view(6,4,-1).mean(1)
    d=(x[:,None]-y[None,:]).square().sum(-1)
    out=[]
    for s,u in enumerate(d):
        t=s%6
        near=int(u.argmin())
        out.append(dict(arm=mode,set_id=s//6,topic=t,nearest=near,exact=int(near==t),
                  role=int(near%3==t%3),source=int(near//3==t//3),distance=float(u[t]),
                  margin=float(torch.cat((u[:t],u[t+1:])).min()-u[t]),
                  opposite=float(u[(t+3)%6]-u[t])))
    return out


def half(field,reverse=False):
    c=torch.arange(6)//3
    region=torch.arange(32)//16
    mask=(c[:,None]==region[None,:])^reverse
    return field*mask[None,:,:,None]


def inspect(net,base,pins,bank,q,target):
    snapshot=bank.clone()
    seen=optics(pins,[(u[0],) for u in task.u.ASK])
    seen=seen.unsqueeze(0).expand(len(q),-1,-1,-1)
    out={}
    for m in METHODS:
        reference=m in ("teacher","reverse","both")
        reader=base if reference else net
        which=seen.roll(3,1) if m=="reverse" else seen if reference else q
        rows=bank[:,None].expand(-1,6,-1,-1)
        if m in ("other","side","both"):
            rows=half(rows,m=="other")
        resp=reader.attend(rows.flatten(0,1),which.flatten(0,1))
        good,bad,tie=cell.outcome(reader,resp,target)
        side=resp.evidence.view(len(q),6,2,16).sum(-1)
        diff=(side[:,:,0]-side[:,:,1])*torch.tensor([1,1,1,-1,-1,-1])
        out[m]=dict(exact=good.int().tolist(),opposite=bad.int().tolist(),
            tie=tie.int().tolist(),side=(diff>1.e-6).int().tolist())
    assert torch.equal(snapshot,bank)
    return out


def summarize(tables,old):
    out=[]
    first=torch.tensor(old["fixed"]["exact"]).bool()
    side0=torch.tensor(old["fixed"]["side"]).bool()
    for mode in MODES:
        per=tables[mode]
        assert per["unchanged"]==old[mode]
        standard=torch.tensor(old[mode]["exact"]).bool()
        limit=int(torch.tensor(per["other"]["exact"]).sum())
        for m in METHODS:
            v=per[m]
            x=torch.tensor(v["exact"]).bool()
            side=torch.tensor(v["side"]).bool()
            assert x.shape==(128,6)
            saved=int((x&~standard).sum())
            hurt=int((~x&standard).sum())
            damage=first&~x
            away=int((damage&side0&~side).sum())
            same=int((damage&side0&side).sum())
            rest=int((damage&~side0).sum())
            assert away+same+rest==int(damage.sum())
            out.append(dict(arm=mode,method=m,answers=int(x.sum()),pairs=int(x.view(64,-1).all(1).sum()),
               swaps=int(torch.tensor(v["opposite"]).sum()),source=int(side.sum()),
               fixed=saved,spoiled=hurt,vs_base=int((x&~first).sum()),lost=int(damage.sum()),away=away,
               stayed=same,prior_wrong_side=rest,lead=int(saved>=hurt+64 and hurt<=16 and limit<=8)))
    return out


@torch.no_grad()
def run(h,a,i,k,again):
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    path=folder(h,a,i,k)
    path.mkdir(exist_ok=True)
    p=main.folder(h,a,i,k)
    cfg=config(h,a,i,k)
    seal=put(path/"settings.json",cfg,again)
    base,pins=main.models(h,read(p/"settings.json"))
    fixed=read(p/"result.json")["tables"]["new"]
    net=main.copy.deepcopy(base)
    before={name:x.detach().clone() for name,x in base.topic.state_dict().items()}
    X=r.prepare(pins,task.deck("new"))
    obs=[]
    tables={}
    for mode in (MODES[::-1] if again else MODES):
        transfer.load_arm(net,p,mode,before)
        obs.extend(compare(net,pins,mode))
        local={m:{v:[] for v in ("exact","opposite","tie","side")} for m in METHODS}
        for row in torch.arange(128).split(8):
            pair,q,labels,sham=r.take(X,row)
            b=base.load_pair(pair,cell.phase("signed",sham))
            assert torch.equal(net.load_pair(pair,cell.phase("signed",sham)),b)
            vals=inspect(net,base,pins,b,q,labels)
            for n,v in vals.items():
                for name,col in v.items():
                    local[n][name].extend(col)
        tables[mode]=local
    groups=summarize(tables,fixed)
    obs.sort(key=lambda s:(s["arm"],s["set_id"],s["topic"]))
    proof=put(path/"result.json",dict(config=seal,observations=obs,tables=tables,groups=groups),again)
    if again:
        put(path/"restart.json",dict(result=proof,replayed=1))
    print(a,i,k,again,[(z["answers"],z["away"],z["stayed"]) for z in groups if z["arm"] in ("fixed","paired")])


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],"--restart" in sys.argv)
