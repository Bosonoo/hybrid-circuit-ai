"""One additional factor in CREWCALL. The original model, loss, teacher and proofs are unchanged."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crewcallr_cases as z
import crewcall_run as parent
from crewcall_run import (c,torch,sha,read,save,restore,verify,snapshot,arrays,
                          generate,assess,learn,digest)
PINS=("04567444cf2cefb72739216e008e11a7f101b3db79e61bdc45a48413b8c078b2",
      "fe932fdce2fbd9b1c55ea89559533bb5bc5d83599c4fe49b53fb6390a2bf81d3",
      "30a7ed82435e6556c76cabdea24d167c7c5147713818a8ea9c167d62fe2eea44")


def site(home,i,a,name):
    assert name in z.VERSIONS and a in ("rc","gru") and i in (1,2,3)
    return home/f"v2crewcallr{i}"/a/name


def scripts():
    return dict(**parent.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
                                     ("crewcallr_cases","crewcallr_run")})


def make(i,a,name):
    cfg,net,opt,teacher,y,sets,raw=parent.make(i,a)
    courses=z.make(i)
    summary=z.audit(i,courses)
    assert c.seal(summary)==PINS[i-1]
    cfg.update(version=name,summary=summary[name],script=scripts(),samples=z.VARIANTS,shuffle=z.SEED)
    catalogue=[]
    for sub in courses[name]:
        tx,ty=arrays(z.flatten(sub))
        norm=torch.cat((tx,ty[:,:3].clamp_min(0)),1)
        assert ty.ne(-100).sum().item()==864
        catalogue.append((norm,ty))
    assert torch.equal(catalogue[0][0],teacher) and torch.equal(catalogue[0][1],y)
    examples=z.flatten(sorted(set(z.chain.from_iterable(courses[name]))))
    assert len(examples)==cfg["summary"]["examples"]
    return cfg,net,opt,teacher,y,sets,raw,catalogue,z.curriculum(i),examples


def run(home,i,a,name,mode):
    assert mode in ("pilot","fit","exam","repeat")
    assert not any((q/".git").exists()for q in (home,*home.parents))
    assert shutil.disk_usage(home).free>17*2**30
    t0=time.monotonic()
    d=site(home,i,a,name)
    d.mkdir(exist_ok=True,parents=True)
    cfg,net,opt,x,y,sets,q,catalog,order,allcases=make(i,a,name)
    path=d/(mode+".json")
    if path.exists():
        assert read(path)["config"]==cfg
        print("verified prior",i,a,mode)
        return
    if mode=="pilot":
        checks=verify(net,x,y)
        first=assess(net,sets,q,0,-1,0.)
        t=time.monotonic()
        floor,peak=288,0.
        for j in range(1,111):
            n,v,_=learn(net,opt,*catalog[order[j-1]],j>100)
            floor,peak=min(floor,n),max(peak,v)
            if j==100:mid=assess(net,sets,q,100,floor,peak)
        dt=time.monotonic()-t
        projected=dt*c.N/110*1.25+120.
        outcome=int(projected<=7200)
        save(path,dict(config=cfg,seconds=dt,projected=projected,allow=outcome,
              initial=first,mid=mid,sample=checks,model=digest(net.state_dict())))
        print("CREWCALLR",i,a,name,mode,dt,projected,outcome,checks["gap"],flush=True)
        return
    starter=site(home,1,a,"rich")/"pilot.json"
    prelim=read(starter)
    assert prelim["config"]["script"]==cfg["script"]and prelim["allow"]
    if mode=="fit":
        at=0
        tape=[]
        seconds=[]
        curve=[assess(net,sets,q,0,-1,0.)]
        for j in reversed(c.SAVES):
            if not(d/f"step{j}.json").exists():continue
            data=restore(d,cfg,net,opt,j)
            at=j
            curve,tape,seconds=data["curve"],data["tape"],data["seconds"]
            assert assess(net,sets,q,j,curve[-1]["floor"],curve[-1]["peak"])==curve[-1]
            break
        offset=time.monotonic()
        floor,peak=288,0.
        for j in range(at+1,c.N+1):
            n,v,z=learn(net,opt,*catalog[order[j-1]],100<j<=110)
            if z is not None:tape.append(z)
            floor,peak=min(floor,n),max(peak,v)
            if j%c.FREQ:continue
            curve.append(assess(net,sets,q,j,floor,peak))
            seconds.append(time.monotonic()-offset)
            floor,peak=288,0.
            if j in c.SAVES:
                snapshot(d,cfg,net,opt,j,curve,tape,seconds)
                print("CREWCALLR",i,a,name,j,curve[-1]["practice"],curve[-1]["monitor"],
                      round(sum(seconds),1),flush=True)
            offset=time.monotonic()
        assert len(tape)==10 and len(curve)==321
        if name=="rich" and i==1:
            assert prelim["initial"]==curve[0]and prelim["mid"]==curve[1]
            assert tape[-1]["net"]==prelim["model"]
        save(path,dict(config=cfg,pilot=sha(starter),offset=at,tape=tape,curve=curve,
                       seconds=seconds,elapsed=time.monotonic()-t0))
        return
    fit=read(d/"fit.json")
    assert fit["config"]==cfg and fit["pilot"]==sha(starter)
    data=restore(d,cfg,net,opt,100)
    assert fit["curve"][:2]==data["curve"]
    for j,receipt in enumerate(fit["tape"],101):
        _,_,candidate=learn(net,opt,*catalog[order[j-1]],True)
        assert receipt==candidate
    for j in c.SAVES:
        obj=restore(d,cfg,net,opt,j)
        row=obj["curve"][-1]
        assert fit["curve"][:1+j//c.FREQ]==obj["curve"]
        assert assess(net,sets,q,j,row["floor"],row["peak"])==row
    assert obj["tape"]==fit["tape"]
    checks=verify(net,x,y)
    splits={}
    scores={}
    for k in (range(4) if mode=="exam"else reversed(range(4))):
        part=sets[k]
        raw,_=arrays(part)
        label=c.SPLITS[k]
        splits[label]=generate(net,raw)
        scores[label]=c.tally(part,splits[label])
        if k<2:assert c.seal(splits[label])==row[label+"_path"]
    batch,_=arrays(allcases)
    splits["trained"]=generate(net,batch)
    scores["trained"]=c.tally(allcases,splits["trained"])
    value=dict(original=sha(d/"fit.json"),replay=c.seal(fit["tape"]),checks=checks,
               cases=splits,counts=scores,decision=c.marks(fit["curve"],scores))
    if mode=="repeat":assert value==read(d/"exam.json")["proof"]
    save(path,dict(config=cfg,proof=value,elapsed=time.monotonic()-t0))
    print("CREWCALLR",i,a,name,mode,value["decision"],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for arg in sys.argv[3:]:
        i,a,name=arg.split("/")
        run(Path(sys.argv[1]),int(i),a,name,sys.argv[2])
