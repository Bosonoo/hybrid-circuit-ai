"""BULKHEAD. A single calibrated current with the language and switch layers frozen."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchplate_fit import checkpoint,snapshot,read,save,sha,torch,fingerprint,F
import sailloft_run as old
import bulkhead_cases as lessons
import bulkhead_cell as cell
from bulkhead_cases import ARMS,pin,STEPS,MODES
ROOT="v2bulkhead28"
COURSE=("f272d66b5de3b8938afe1dcfb286a8756ad65cd8f4524314d30d897700630113",
        "917db6ed88edba764bb65a1c04370929dc2851c4745c9328f6d9f42bd9d43f50",
        "6a2eaf11c03ca6dc087d64a4dda59e1534f1f1b293822b897d18ce13f9751694")


def code():
    return dict(base=pin(old.code()),schedule=sha(Path(lessons.__file__)),cell=sha(Path(cell.__file__)),
                previous=sha(Path(cell.parent.__file__)),train=sha(Path(__file__)))


def place(h,i,a=""):
    assert h.is_dir()and h==h.resolve()and a in ("",*ARMS)and i in (1,2,3)
    p=h/ROOT/str(i)/a
    assert p.resolve()==p and not any((r/".git").exists()for r in p.parents)
    return p


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(f.stat().st_size for f in (h/ROOT).rglob("*")if f.is_file())<2**31


@torch.no_grad()
def data(h,out,i):
    start=time.monotonic()
    guard(h,start)
    stack,_,_,meta=old.source(h,out,i)
    s=stack[2];reader=stack[3]
    raw=lessons.schedule(i)
    assert pin(raw)==COURSE[i-1]
    package=[]
    for j,(lines,y,z)in enumerate(raw):
        seen=s.lines(lines)
        features=cell.currents(reader,seen)
        if not j%32:
            # TAILGATE substitutes an endpoint for the maximum in open().
            # Verify the registered mean/max from posts *before* this substitution.
            sites=[];effective=[]
            a=reader.posts.register_forward_pre_hook(lambda _,args:sites.append(args[0]))
            b=reader.open.register_forward_pre_hook(lambda _,args:effective.append(args[0]))
            try:
                logits=reader(seen,"both")[0]
            finally:
                b.remove();a.remove()
            assert len(sites)==len(effective)==1
            assert torch.equal(features[1],cell.pool(sites[0],seen[2]))
            assert torch.equal(reader.open(effective[0]),logits)
            assert len(lines)==32
        package.append((features,torch.tensor(y).float(),torch.tensor(z).float()))
    assert fingerprint(reader.state_dict())==meta["receiver"]
    guard(h,start)
    return package,dict(reference=pin(meta),input=fingerprint(package),reader=meta["receiver"])


def fit(h,i,arm,phase,packet,source):
    assert phase in ("pre","fit")
    begin=time.monotonic()
    guard(h,begin)
    early=phase=="pre"
    d=place(h,i,arm)
    d.mkdir(parents=True,exist_ok=True)
    path=d/(phase+".json")
    torch.manual_seed(348718+5011*i)
    model=cell.Charge(arm)
    cfg=dict(i=i,arm=arm,code=code(),start=fingerprint(model.state_dict()),rate=.02,
             steps=STEPS,course=COURSE[i-1],engine=str(torch.__version__),**source)
    if path.exists():
        receipt=read(path)
        assert receipt["cfg"]==cfg
        checkpoint(d,100 if early else STEPS,cfg,receipt["mark"])
        return
    opt=torch.optim.Adam(model.parameters(),lr=cfg["rate"],foreach=False)
    log=[]
    if not early:
        first=read(d/"pre.json")
        assert cfg==first["cfg"]
        base=checkpoint(d,100,cfg,first["mark"])
        log=first["rows"][:100]
        assert base["log"]==pin(log)
        model.load_state_dict(base["net"],strict=True)
        opt.load_state_dict(base["opt"])
    for j in range(len(log)+1,(110 if early else STEPS)+1):
        view,truth,shuffled=packet[j-1]
        goal=shuffled if arm=="scramble"else truth
        opt.zero_grad(set_to_none=True)
        v=model(view).squeeze(1)
        if j==1:assert not v.any()
        loss=F.binary_cross_entropy_with_logits(v,goal)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
        if j==1:assert norm>0
        opt.step()
        activity=v.detach().sigmoid()
        row=dict(j=j,loss=round(loss.item()*1.e6),norm=round(norm.item()*1.e6),
                 right=int(((v>0)==truth).sum()),classed=int(((v>0)==goal).sum()),
                 direct=round(float(activity[:16].mean())*1.e6),older=round(float(activity[16:].mean())*1.e6),
                 model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()))
        if not early and j<=110:assert first["rows"][j-1]==row
        log.append(row)
        if j in (100,STEPS):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,log=pin(log),net=model.state_dict(),opt=opt.state_dict()))
    guard(h,begin)
    save(path,dict(cfg=cfg,mark=mark,rows=log,seconds=time.monotonic()-begin,replay=0 if early else 10))
    print("BULKHEAD",i,arm,phase,len(log),sum(x["right"]for x in log[-64:]),"/ 2048",flush=True)


def load(h,i,arm):
    d=place(h,i,arm)
    first,end=(read(d/(p+".json"))for p in ("pre","fit"))
    cfg=first["cfg"]
    assert cfg==end["cfg"]and cfg["i"]==i and cfg["arm"]==arm and cfg["code"]==code()
    assert cfg["steps"]==STEPS==len(end["rows"])and cfg["course"]==COURSE[i-1]
    assert first["rows"]==end["rows"][:110]and end["replay"]==10
    assert cfg["engine"]==str(torch.__version__)
    for v,k in ((first,100),(end,STEPS)):
        obj=checkpoint(d,k,cfg,v["mark"])
        assert obj["log"]==pin(v["rows"][:k])and fingerprint(obj["net"])==v["rows"][k-1]["model"]
    model=cell.Charge(arm)
    model.load_state_dict(obj["net"],strict=True)
    return model.eval().requires_grad_(False),end


if __name__=="__main__":
    old.pa.fit.setup()
    home,out=map(Path,sys.argv[1:3])
    for n in sys.argv[4:]:
        i=int(n)
        packet,source=data(home,out,i)
        for a in ARMS:fit(home,i,a,sys.argv[3],packet,source)
        assert fingerprint(packet)==source["input"]
