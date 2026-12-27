"""STORYPORT. Fresh processes for timing, physical restart and training.

Only the inspected synthetic course, certified OPEN export and local code.
A local optimizer file is never part of the returned package.
"""
from pathlib import Path
import sys,os,time,hashlib,json,shutil,subprocess
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import briar_core as k
from briar_core import w,proof
import storyport_scan as scan


HERE=Path(__file__).resolve().parent
WALL=7200
ARMS=("fixed","varied","whole","short","emphasis")
SEND=("pilot.json","pre.json","step100.json","fit.json","writer.f32")
PINNED=("storyport_run","storyport_scan","briar_core","briar_deck")
END=1024
TIMING=200
CUT=100


def put(path,body):
    assert not path.exists()
    tmp=path.with_name(path.name+f".{os.getpid()}.pending")
    with tmp.open("xb") as f:
        if path.suffix==".pt":torch.save(body,f)
        else:f.write(json.dumps(body,separators=(",",":"),sort_keys=True,allow_nan=False).encode())
        f.flush()
        os.fsync(f.fileno())
    assert not path.exists()
    tmp.rename(path)
    if path.suffix==".json":assert w.read(path)==body
    return w.digest(path)


class Safety:
    def __init__(self,home):
        self.home=home
        self.top=0
        self.pause=0.
        self.start=time.monotonic()
        self.sample()

    def sample(self):
        if shutil.disk_usage(self.home).free<17*2**30:raise RuntimeError("storage floor")
        if time.monotonic()-self.start>WALL:raise RuntimeError("wall cutoff")
        t0=time.monotonic()
        held=False
        while True:
            s=subprocess.check_output(["nvidia-smi","--query-gpu=temperature.gpu","--format=csv,noheader,nounits"],text=True,timeout=15)
            temp=int(s.strip())
            self.top=max(temp,self.top)
            if not 0<temp<86:raise RuntimeError("heat")
            if temp<83 and not held or temp<=79:break
            if time.monotonic()-t0>300:raise RuntimeError("cooling pause")
            held=True
            time.sleep(2)
        if held:self.pause+=time.monotonic()-t0
        return temp


def changes(home, i, net, part):
    import numpy as np
    base = home/f"v2seafoldcourse{i}"/"initial.f32"
    assert w.digest(base) == w.PARENTS[i - 1]
    selected = set(map(id, part.parameters()))
    total = {"plain": 0, "earlier": 0}
    start = 0
    with base.open("rb") as f:
        for v in net.parameters():
            prev = np.fromfile(f, dtype="<f4", count=v.numel())
            now = v.detach().cpu().numpy().reshape(-1)
            assert len(prev) == len(now) and np.isfinite(now).all()
            total["plain" if id(v) in selected else "earlier"] += int((now != prev).sum())
            start += v.numel()
        assert not f.read(1)
    assert start == w.AMOUNT and min(total.values()) > 0
    return total



def mode(arm):
    assert arm in ARMS
    return "whole" if arm in ("fixed","varied") else arm


def check_arrays(deck,rows):
    pack=[]
    for name in "xye":
        v=rows[name]
        assert v.shape==(1024,4,1024)and v.dtype==np.dtype("<i2")
        assert hashlib.sha256(v.tobytes()).hexdigest()==deck[name]
        pack.append(v)
    x,y,e=pack
    assert x.min()>=0 and x.max()<4096 and not x[:,:,0].any()
    assert np.all((y==-100)|((y>=3)&(y<4096)))and np.all(y[:,:,0]==-100)
    assert e.min()==0 and e.max()==1 and not e[:,2:].any()
    assert (y!=-100).sum((0,2)).tolist()==deck["sizes"] and int(e.sum())==deck["marks"]
    assert e[:,:2,256:512].any(-1).all() and not ((y<0)&(e>0)).any()
    assert not ((y>=0)&(y!=np.roll(x,-1,axis=-1))).any()
    return pack


def ingredients(loc,i,arm):
    code=arm if arm in ("fixed","varied")else "briar"
    config=w.read(loc/"lessons.json")
    assert config["seed"]==i
    deck=config["lessons"][code]
    data={v:np.fromfile(loc/f"{code}_{v}.i16",dtype="<i2").reshape(END,4,1024)for v in "xye"}
    return deck,check_arrays(deck,data)


def specification(loc,i,arm,deck):
    return dict(seed=i,arm=arm,start=w.PARENTS[i-1],count=w.AMOUNT,faster=w.CHANGE,state=28197,
                scope=mode(arm),deck=deck,model=w.stamp(w.code()),
                programs={n:w.digest(loc/(n+".py"))for n in PINNED},
                steps=END,first=CUT,groups=4,width=1024,chunk=k.CHUNK,
                horizon=k.CHUNK if arm=="short"else 1024,action=4 if arm=="emphasis"else 1,
                shares=[.5,.25,.25],optimizer="Adam",clip=1.,schedule="cosine50",
                rate=k.RATE,lower=k.PART,end=k.fade(END),bits="bf16",runtime=str(torch.__version__))


def save(folder,net,opt,tail,cfg,rows,times):
    assert len(rows)==len(times)==CUT
    state=dict(net=net.state_dict(),opt=opt.state_dict(),config=cfg,cpu=torch.get_rng_state(),
               gpu=torch.cuda.get_rng_state(),tail=tail,history=rows,durations=times)
    h=proof(net,opt,tail)
    assert h==rows[-1]["proof"]
    file=put(folder/"step100.pt",state)
    put(folder/"step100.json",dict(file=file,spec=w.stamp(cfg),params=w.flat(net),proof=h,
          live=k.tape(tail),at=CUT,history=w.stamp(rows),durations=w.stamp(times)))


def restore(folder,net,opt,cfg):
    snap=w.read(folder/"step100.json")
    fp=folder/"step100.pt"
    assert snap["spec"]==w.stamp(cfg)and snap["file"]==w.digest(fp)and snap["at"]==100
    value=torch.load(fp,weights_only=True,map_location="cpu")
    assert value["config"]==cfg
    net.load_state_dict(value["net"],strict=True)
    opt.load_state_dict(value["opt"])
    tail=tuple(tuple(x.cuda()for x in group)for group in value["tail"])
    assert k.tape(tail)==snap["live"]and w.flat(net)==snap["params"]
    assert proof(net,opt,tail)==snap["proof"]
    rows,times=value["history"],value["durations"]
    assert w.stamp(rows)==snap["history"]and w.stamp(times)==snap["durations"]
    torch.set_rng_state(value["cpu"])
    torch.cuda.set_rng_state(value["gpu"])
    return rows,times


def pack(folder,i,arm):
    trial=w.read(folder/"fit.json")
    assert trial["end"]==END and trial["restored"]==10
    docs={n:[(folder/n).stat().st_size,w.digest(folder/n)]for n in SEND}
    assert docs["writer.f32"]==[4*w.AMOUNT,trial["combined"]]
    head=dict(seed=i,arm=arm,files=docs,whole=trial["combined"],trainer=w.digest(Path(__file__)))
    put(folder/"return.json",head)
    return head


def run(source,destination,i,arm,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("pilot","pre","fit","pack")
    assert i in (1,2,3)and arm in ARMS and k.N==END
    assert source.is_dir()and destination.is_dir()and not any((p/".git").exists()
                for x in (source,destination)for p in (x,*x.parents))
    folder=destination/f"v2storyport{i}"/arm
    folder.mkdir(exist_ok=True,parents=True)
    assert not(folder/(phase+".json")).exists()
    if phase=="pack":return pack(folder,i,arm)
    start_time=time.monotonic()
    therm=Safety(folder)
    loc=source/f"v2seafoldcourse{i}"
    deck,arrays=ingredients(loc,i,arm)
    cfg=specification(loc,i,arm,deck)
    if phase!="pilot":
        pilot=w.read(folder/"pilot.json")
        assert pilot["spec"]==cfg and pilot["permit"]
    info=w.prepare(loc,"cuda")
    assert info["seed"]==i and info["weights"]==cfg["start"]
    scan.check()
    scan.enable()
    net=w.build(loc,info,"cuda",False).requires_grad_(True).train()
    part=w.select(net)
    assert w.flat(net)==cfg["start"]and sum(v.numel()for g in net.initial(4)for v in g)==4*cfg["state"]
    opt=k.opt(net,part)
    x,y,e=(torch.from_numpy(v).to("cuda",dtype=torch.long)for v in arrays)
    torch.cuda.reset_peak_memory_stats()
    rows,times=[],[]
    if phase=="fit":
        rows,times=restore(folder,net,opt,cfg)
        pre=w.read(folder/"pre.json")
        assert len(rows)==CUT and pre["spec"]==cfg and rows==pre["history"][:CUT]
        assert not x[CUT,:,0].count_nonzero()
    start=len(rows)
    audit=k.temporal_check(net,x[start],y[start],e[start])
    therm.sample()
    before=time.monotonic()
    engine=k.Graph(net,opt,x[start],y[start],e[start],mode(arm))
    assert engine.eligible==w.AMOUNT
    cold=time.monotonic()-before
    stop={"pilot":TIMING,"pre":110,"fit":END}[phase]
    for j in range(start+1,stop+1):
        if j%25==1:therm.sample()
        at=time.monotonic()
        record,tail=engine.tick(j,x[j-1],y[j-1],e[j-1])
        if phase=="fit"and j<=110:assert pre["history"][j-1]==record
        assert torch.cuda.max_memory_allocated()<=k.LIMIT
        torch.cuda.synchronize()
        times.append(time.monotonic()-at)
        rows.append(record)
        if j==CUT and phase=="pre":save(folder,net,opt,tail,cfg,rows,times)
        if j in (1,100,110,stop)or j%128==0:
            print("train",i,arm,j,record["active"][0]if "active"in record else engine.eligible,
                  round(record["loss"],5),round(sum(times),1),flush=True)
    assert len(rows)==len(times)==stop
    if phase=="fit":
        assert rows[:110]==pre["history"]and start==CUT
        assert rows[:TIMING]==pilot["history"]
        combined=w.dump_flat(folder/"writer.f32",net)
    else:
        combined=w.flat(net)
        if phase=="pre":assert rows==pilot["history"][:110]
    diff=changes(source,i,net,part)
    therm.sample()
    record=dict(spec=cfg,earlier=audit,control=engine.control,cold=cold,
                peak=torch.cuda.max_memory_allocated(),end=stop,start=start,
                restored=10 if phase=="fit"else 0,maximum=therm.top,pause=therm.pause,
                elapsed=time.monotonic()-start_time,history=rows,durations=times,combined=combined,changes=diff)
    if phase=="pilot":
        seconds=sum(times)
        budget=1.25*(seconds*(END+10)/TIMING+2*max(0.,record["elapsed"]-seconds)+120.)
        record.update(seconds=seconds,projection=budget,permit=0<budget<1600 and record["peak"]<=k.LIMIT)
    put(folder/(phase+".json"),record)


if __name__=="__main__":
    assert len(sys.argv)==6
    run(*map(Path,sys.argv[1:3]),int(sys.argv[3]),*sys.argv[4:])
