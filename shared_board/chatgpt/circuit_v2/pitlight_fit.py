"""PITLIGHT. Fixed practice calibration and teacher-only permission losses."""
from pathlib import Path
import time,sys,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import duologue_fit as original
import pitlight_cell as cell
from pitlight_cell import FROZEN,TRAIN as ARMS,ALL
from duologue_fit import (read,save,setup,sha,pin,fingerprint,torch,checkpoint,stream,
     snapshot,DECK,EXTRA,PRAC,STEPS,PARAMS,pair,sample,Floor,previous)

ROOT="v2pitlight29"
MODES=("direct","original",*ALL)


def code():
    return dict(start=pin(original.code()),op=sha(Path(cell.__file__)),lesson=sha(Path(__file__)))


def place(h,i,a=""):
    assert h.is_dir()and h.is_absolute()and h.resolve()==h and i in (1,2,3)and a in ("",*ARMS)
    d=h/ROOT/str(i)/a
    assert d==d.resolve()and not any((q/".git").exists()for q in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30+16*2**20
    assert all(sum(v.stat().st_size for v in d.rglob("*")if v.is_file())<2**29-16*2**20 for d in (h/ROOT).iterdir())


def check(h,i,rec):
    z=read(place(h,i)/"calibrated.json")
    p=z["proof"]
    assert z["stamp"]==pin(p)and p["source"]==pin(rec["cfg"])and p["seed"]==i
    assert p["target"]==rec["rows"][-1]["model"]and p["code"]==code()
    assert 0<=p["bias"]<1.e4 and p["n"]==49152
    return p


def calibrate(h,i):
    t=time.monotonic()
    d=place(h,i)
    guard(h,t)
    net,rec=original.load(h,i,"equal")
    data,info=original.material(h,h/"v2inlet27",i)
    assert all(rec["cfg"][k]==v for k,v in info.items())
    initial=fingerprint(net.state_dict())
    bias,proof=cell.calibration(net,i,data)
    assert fingerprint(net.state_dict())==initial
    a=dict(seed=i,source=pin(rec["cfg"]),code=code(),target=initial,bias=bias,mean=proof,n=512*96)
    path=d/"calibrated.json"
    if not path.exists():save(path,dict(proof=a,stamp=pin(a),ms=round(1000*(time.monotonic()-t))))
    assert check(h,i,rec)==a
    guard(h,t)
    print("PITLIGHT calibration",i,bias,proof,flush=True)


def fit(h,i,mode,a,material,info,t):
    assert mode in ("pre","fit")and a in ARMS
    d=place(h,i,a)
    dest=d/(mode+".json")
    pre=mode=="pre"
    seed=194983+i*557
    torch.manual_seed(seed)
    model=cell.create(i,a).train()
    paths,quotes=material
    assert fingerprint(model.state_dict())==info["initial"]
    cfg=dict(seed=i,arm=a,init=seed,steps=STEPS,lr=.004,n=PARAMS,added=0,deck=DECK,exam=EXTRA,
             engine=str(torch.__version__),code=code(),start=fingerprint(model.state_dict()),**info)
    if dest.exists():
        record=read(dest)
        assert record["cfg"]==cfg
        checkpoint(d,100 if pre else STEPS,cfg,record["mark"])
        return
    opt=torch.optim.Adam(model.parameters(),lr=cfg["lr"],foreach=False)
    trace=[]
    if not pre:
        early=read(d/"pre.json")
        assert early["cfg"]==cfg and len(early["rows"])==110
        q=checkpoint(d,100,cfg,early["mark"])
        model.load_state_dict(q["net"],strict=True)
        opt.load_state_dict(q["opt"])
        trace=early["rows"][:100]
        assert q["log"]==pin(trace)and fingerprint(opt.state_dict())==trace[-1]["optimizer"]
    order=stream(i)*4
    assert pin(order)==info["order"]
    t0=time.monotonic()
    for j in range(1+len(trace),111 if pre else STEPS+1):
        k=order[j-1]
        flip=((j-1)//128)%2
        opt.zero_grad(set_to_none=True)
        batch=sample(i,k,(j-1)//128,"together",quotes)
        loss,row=cell.learn(model,(paths[k][flip],paths[k][2]),batch,a)
        assert loss.isfinite()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        row.update(step=j,batch=k,mirror=flip,norm=round(float(norm)*1.e6))
        if j==1 or 100<=j<=110 or j%128==0:
            row.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()),
                       writer=fingerprint(model.state_dict()))
            guard(h,t)
        if not pre and j<=110:assert row==early["rows"][j-1]
        trace.append(row)
        if j in (100,1024,2048,STEPS):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,net=model.state_dict(),opt=opt.state_dict(),log=pin(trace)))
            if j==1024:early=mark
            if j==2048:mid=mark
            print("PITLIGHT",i,a,j,row["combined"],round(time.monotonic()-t0,1),flush=True)
    elapsed=time.monotonic()-t0
    if not pre:assert sum(v["pieces"]+v["terms"]for v in trace)==cfg["pieces"]
    assert fingerprint(paths)==cfg["paths"]
    save(dest,dict(cfg=cfg,rows=trace,mark=mark,seconds=elapsed,
                early=None if pre else early,mid=None if pre else mid,replay=0 if pre else 10))


def load(h,i,a):
    if a in FROZEN:
        net,rec=original.load(h,i,"equal")
        base=check(h,i,rec)
        shift=base["bias"]if a=="constant"else 0.
        return cell.create(i,a,shift,net.state_dict()).eval().requires_grad_(False),rec
    d=place(h,i,a)
    x,y=[read(d/(p+".json"))for p in ("pre","fit")]
    cfg=x["cfg"]
    assert cfg==y["cfg"]and cfg["seed"]==i and cfg["arm"]==a and cfg["code"]==code()
    assert cfg["deck"]==DECK and cfg["exam"]==EXTRA and cfg["practice"]==PRAC[i-1]
    assert cfg["engine"]==str(torch.__version__)and cfg["n"]==PARAMS and cfg["added"]==0
    assert cfg["order"]==pin(stream(i)*4)and cfg["steps"]==STEPS and cfg["lr"]==.004
    assert len(x["rows"])==110 and len(y["rows"])==STEPS and x["rows"]==y["rows"][:110]and y["replay"]==10
    assert cfg["extract"]==pin(read(original.place(h,i)/"material.json"))
    assert cfg["voices"]==pin(read(pair.folder(h,i)/"material.json"))
    for mark,j in ((x["mark"],100),(y["early"],1024),(y["mid"],2048),(y["mark"],STEPS)):
        q=checkpoint(d,j,cfg,mark)
        assert fingerprint(q["opt"])==y["rows"][j-1]["optimizer"]
        assert q["log"]==pin(y["rows"][:j])and fingerprint(q["net"])==y["rows"][j-1]["model"]
    dst=cell.create(i,a).eval().requires_grad_(False)
    dst.load_state_dict(q["net"],strict=True)
    assert fingerprint(dst.state_dict())==y["rows"][-1]["writer"]
    return dst,y


def phase(h,out,i,mode):
    # Fitting is isolated from all examiner observations.
    v,info=original.material(h,out,i)
    _,ref=original.load(h,i,"equal")
    assert all(ref["cfg"][k]==r for k,r in info.items())
    check(h,i,ref)
    for a in ARMS:fit(h,i,mode,a,v,info,time.monotonic())
    if mode=="fit":
        histories=[ref]+[load(h,i,a)[1]for a in ARMS]
        for k in ("initial","order","pieces","practice","voices","paths","material"):
            assert len({r["cfg"][k]for r in histories})==1
        for k in ("batch","mirror","active","more","pieces","terms","voice"):
            assert len({pin([u[k]for u in r["rows"]])for r in histories})==1
        print("PITLIGHT",i,info["pieces"],"matched and verified",flush=True)


if __name__=="__main__":
    setup()
    h=Path(sys.argv[1])
    assert Path(sys.argv[2])==h/"v2inlet27"
    for v in sys.argv[4:]:
        if sys.argv[3]=="calibrate":calibrate(h,int(v))
        else:phase(h,Path(sys.argv[2]),int(v),sys.argv[3])
