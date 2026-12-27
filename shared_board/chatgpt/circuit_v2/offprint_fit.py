"""OFFPRINT. Isolate the polarity correction at identical initialisation and exposure."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crossfade_fit as base
import offprint_cases as c
from offprint_cases import ARMS,STEPS,pin
from crossfade_fit import (cell,prev,guard,checkpoint,snapshot,fingerprint,sha,save,read,torch,rows,BUDGET,batch,update)
DECK="18314210be8f412ecc275874273e4104bc397a544776d34091c7f264ec215740"
COURSE=("80533da26d6e2bf7e939a594437f7586dbbde4aab59032deb8eae425556c155c",
        "609b5972ee74d005c1411879d66d58e75a86dabc5d02d0fa6af59582d1f95668",
        "8cd268a55eea7957a98758242c75737e53044a4e77152df6cf23a99b85698d08")


def scripts():
    return {**base.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
             ("offprint_fit","offprint_cases","offprint_semantics","headline_cases")}}


def path(home,i,arm=None):
    assert i in (1,2,3)and arm in (None,*ARMS)
    d=home/"v2offprint28"/str(i)/(arm or "")
    assert d==d.resolve()and not any((a/".git").exists()for a in (d,*d.parents))
    return d


def resources(home,start):
    guard(home,start)
    assert time.monotonic()-start<3600
    assert sum(p.stat().st_size for p in (home/"v2offprint28").rglob("*")if p.is_file())<2560*2**20


def build(home,i,arm):
    net,ref=base.build(home,i,arm)
    past,=[z for z in rows("fits","crossfade")if z["seed"]==i and z["arm"]==arm]
    assert ref["first"]==past["initial"]and ref["practice"]==past["course"]
    assert ref["live"]==past["live"]and ref["padded"]==past["padded"]
    assert pin(ref)==past["config"]and ref["deck"]==past["deck"]
    return net,dict(ref,practice=COURSE[i-1],deck=DECK,scripts=scripts(),previous=pin(past))


def train(home,i,arm,phase,packet):
    model,cfg=build(home,i,arm)
    opt=torch.optim.Adam(model.parameters(),lr=cfg["rate"],foreach=False)
    if phase=="check":
        x,mask,z=packet[0]
        assert torch.equal(model(x,mask),model.core(x[:,:,:39],mask))
        record=update(model,opt,packet[0])
        assert record["grad"]>0 and fingerprint(model.state_dict())!=cfg["first"]
        update(model,opt,packet[1])
        assert all(x.grad is not None and x.grad.abs().sum()>0. for x in model.parameters())
        print("OFFPRINT",i,arm,"tested",record["grad"],flush=True)
        return
    start=time.monotonic()
    d=path(home,i,arm)
    d.mkdir(parents=True,exist_ok=True)
    early=phase=="pre"
    f=d/(phase+".json")
    if f.exists():
        obj=read(f)
        assert obj["cfg"]==cfg
        checkpoint(d,100 if early else STEPS,cfg,obj["mark"])
        return
    trace=[]
    if not early:
        pre=read(d/"pre.json")
        assert cfg==pre["cfg"]and len(pre["rows"])==110
        saved=checkpoint(d,100,cfg,pre["mark"])
        model.load_state_dict(saved["net"],strict=True)
        opt.load_state_dict(saved["opt"])
        trace.extend(pre["rows"][:100])
        assert saved["log"]==pin(trace)
    for j in range(len(trace)+1,111 if early else STEPS+1):
        record=update(model,opt,packet[j-1])
        record.update(j=j)
        if j in (1,100,STEPS)or 101<=j<=110 or j%64==0:
            record.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()))
            resources(home,start)
        if not early and 101<=j<=110:assert record==pre["rows"][j-1]
        trace.append(record)
        if j in (100,STEPS):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,net=model.state_dict(),opt=opt.state_dict(),log=pin(trace)))
    resources(home,start)
    elapsed=time.monotonic()-start
    save(f,dict(cfg=cfg,mark=mark,rows=trace,replay=0 if early else 10,seconds=elapsed))
    print("OFFPRINT",i,arm,len(trace),trace[-1]["ok"],round(elapsed,2),flush=True)


def load(home,i,arm,device="cpu"):
    d=path(home,i,arm)
    model,cfg=build(home,i,arm)
    early,end=[read(d/(key+".json"))for key in ("pre","fit")]
    assert early["cfg"]==end["cfg"]==cfg and end["replay"]==10
    assert len(end["rows"])==STEPS and len(early["rows"])==110 and early["rows"]==end["rows"][:110]
    for f,j in ((early,100),(end,STEPS)):
        z=checkpoint(d,j,cfg,f["mark"])
        assert z["log"]==pin(f["rows"][:j])and fingerprint(z["net"])==f["rows"][j-1]["model"]
    model.load_state_dict(z["net"],strict=True)
    return model.eval().requires_grad_(False).to(device),end


def phase(home,i,mode):
    start=time.monotonic()
    assert pin(c.deck())==DECK
    s=prev.get_surface(home,i)
    course=[c.block(i,j)for j in range(1,STEPS+1)]
    assert pin(course)==COURSE[i-1]
    for label in c.COURSES:
        data=[batch(s,b,label)for b in course]
        assert (sum(int(u.sum())for x,u,t in data),sum(u.numel()for x,u,t in data))==BUDGET[i-1]
        for k in c.KINDS:
            train(home,i,k+"_"+label,mode,data)
            resources(home,start)
        del data
        resources(home,start)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[2]=="check":
        c.audit()
        cell.check()
    assert sys.argv[2]in ("check","pre","fit")
    for k in sys.argv[3:]:phase(Path(sys.argv[1]),int(k),sys.argv[2])
