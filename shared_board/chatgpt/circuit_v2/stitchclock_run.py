"""STITCHCLOCK. Retrospective replay. No changes to the original optimisation."""
from pathlib import Path
import sys,json,time,shutil,torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flystitch_run as f
from test_stitchclock_public import LAYOUTS,LENGTHS


def directory(home,i,a):
    assert i in (1,2,3)and a in LAYOUTS
    return home/f"v2stitchclock{i}"/a


def encode(t):
    chars="".join("abcdefx"[k]for k in t.tolist())
    return ".".join(chars[j:j+16]for j in range(0,len(chars),16))


@torch.no_grad()
def view(net,n,sample):
    net.eval()
    x,y,at=sample
    a,z=net.flow(x)
    assert torch.isfinite(a).all()and torch.isfinite(z).all()
    out=a[at[-1]]
    top=out.topk(2,dim=-1)
    guess=top.indices[:,0]
    guess[top.values[:,0]-top.values[:,1]<=1.e-6]=6
    ok=guess==y[-1]
    net.train()
    return dict(length=n,final=encode(guess),right=int(ok.sum()),both=int(ok.view(-1,12).all(-1).sum()),
                proof=f.seal(a,z))


def single(home,pair,header,i,a,samples,phase):
    started=time.monotonic()
    assert shutil.disk_usage(home).free>17*2**30
    d=f.place(home,i,a,"linked")
    prev=f.read(d/"fit.json")
    p=prev["proof"]
    assert p==f.read(d/"repeat.json")["proof"]
    assert p["code"]==f.codes()and p["header"]==header and p["seed"]==i and p["arm"]==a
    assert p["weights"]==f.seal((d/"final.pt").read_bytes())
    root=directory(home,i,a)
    root.mkdir(parents=True,exist_ok=True)
    dest=root/f"{phase}.json"
    origin=f.seal((d/"fit.json").read_bytes())
    source=f.seal(Path(__file__).read_bytes())
    if dest.exists():
        r=f.read(dest)["proof"]
        assert r["source"]==source and r["origin"]==origin
        return
    net=f.initial(pair,a,i)
    assert f.lib.digest(net)==p["first"]
    opt=torch.optim.Adam(net.parameters(),lr=.01,foreach=False)
    log=prev["log"]
    assert len(log)==512
    rows=[]
    for j in range(513):
        if j:
            state=f.step(net,opt,i,j,"linked")
            assert state==log[j-1],(i,a,j)
        if j%16:continue
        train=sum(v["right"]for v in log[max(0,j-16):j])
        model=f.lib.digest(net)
        for n in (LENGTHS if phase=="exam"else reversed(LENGTHS)):
            z=view(net,n,samples[n])
            if j==512:assert z["final"].replace(".","")==p["panels"][str(n)]["final"][:384]
            rows.append(dict(seed=i,arm=a,step=j,model=model,practice=train,**z))
    assert f.lib.digest(net)==p["last"]
    rows.sort(key=lambda z:(z["step"],z["length"]))
    proof=dict(seed=i,arm=a,origin=origin,source=source,replay=f.seal((d/"repeat.json").read_bytes()),
               entry=p["first"],last=p["last"],version=str(torch.__version__),rows=rows)
    if phase=="repeat":assert f.read(root/"exam.json")["proof"]==proof
    elapsed=time.monotonic()-started
    f.lib.save(dest,dict(proof=proof,seconds=elapsed))
    print(i,a,phase,[v["right"]for v in rows[-2:]],round(elapsed,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home,source=map(Path,sys.argv[1:3])
    pair,header=f.base.wire.load(source)
    header=json.loads(json.dumps(header))
    phase=sys.argv[3]
    assert phase in ("exam","repeat")
    samples={}
    for n in LENGTHS:
        x,y,ends=f.deck.panel(n)
        samples[n]=(x[:,:384],y[:,:384],ends)
    for a in sys.argv[4:]or LAYOUTS:
        for i in (1,2,3):single(home,pair,header,i,a,samples,phase)
